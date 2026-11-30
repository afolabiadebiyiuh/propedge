"""Step 6 - Risk Analyst Agent.

An LLM (Claude) gets the trader's question and a set of tools that wrap the
PropEdge engine. It decides which tools to call and in what order, reads the
results, and loops until it can answer. It can PROPOSE a challenge plan, but a
plan is only saved after the human approves it.

Needs ANTHROPIC_API_KEY in the environment (or passed in).
"""
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from propedge import eligibility, execution, metrics, readiness, rules, simulator

DEFAULT_MODEL = "claude-sonnet-5-5"
PLANS_PATH = Path(__file__).resolve().parent.parent / "data" / "approved_plans.json"
MAX_STEPS = 10

SYSTEM_PROMPT = """You are PropEdge's Risk Analyst Agent. You help a funded-trading
(prop firm) trader make risk decisions from their own trade data.

How you work:
- Every number you state must come from a tool result. Never estimate or invent figures.
- Choose only the tools the question needs. Questions about whether to take or how to
  size a challenge need eligibility first: if the trader is NOT eligible, stop there,
  explain which checks failed and what to do instead. Do not simulate for them.
- For sizing questions, run the simulator with the firm's rules and compare risk levels
  on pass rate, breach rate, time to pass and expected cost per funded account.
- Check recent rule breaks and execution quality when they could change the advice.
- You assess risk; you never give trade entries, signals or market predictions.
- When you have a concrete recommendation, call propose_plan. The trader must approve it
  before it is saved, so say that it is waiting for their approval.
- Be concise: lead with the answer, then the 3-5 numbers that justify it."""

TOOLS = [
    {
        "name": "get_performance_stats",
        "description": "Core stats in R after costs: trades, date span, win rate, expectancy with 95% CI, "
                       "profit factor, max drawdown, streaks, profitable years. Optionally only the last N trades.",
        "input_schema": {"type": "object", "properties": {
            "last_n": {"type": "integer", "description": "Only the most recent N trades"}}},
    },
    {
        "name": "check_eligibility",
        "description": "Runs PropEdge's eligibility gate (100+ trades, 3+ years, 95% CI expectancy > 0, "
                       "consistent years, not carried by one year). Returns pass/fail per check.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_readiness_score",
        "description": "Trader Readiness Score 0-100 and level (Beginner / Intermediate / Advanced).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_challenge_simulation",
        "description": "Monte Carlo (bootstrap of the trader's own R results) against a prop firm's rules. "
                       "Compares several risk-per-trade levels plus the 'Golden Bullet' plan (risk sized so "
                       "any 3 wins hit the target).",
        "input_schema": {"type": "object", "properties": {
            "profit_target_pct": {"type": "number"},
            "max_drawdown_pct": {"type": "number"},
            "drawdown_type": {"type": "string", "enum": ["static", "trailing"]},
            "fee": {"type": "number", "description": "Challenge price in USD"},
            "risk_levels_pct": {"type": "array", "items": {"type": "number"},
                                "description": "Risk % per trade to compare, e.g. [0.25, 0.45]"},
        }, "required": ["profit_target_pct", "max_drawdown_pct", "drawdown_type", "fee"]},
    },
    {
        "name": "get_execution_quality",
        "description": "Slippage and latency by trading platform, and slippage cost in R.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "check_rule_breaks",
        "description": "Checks the journal for trades outside the 9:00-11:05 window or beyond 1 trade per day.",
        "input_schema": {"type": "object", "properties": {
            "last_n": {"type": "integer", "description": "Only check the most recent N trades"}}},
    },
    {
        "name": "propose_plan",
        "description": "Propose a challenge plan for the trader to approve. Nothing is saved until they approve.",
        "input_schema": {"type": "object", "properties": {
            "firm_or_account": {"type": "string"},
            "risk_pct": {"type": "number"},
            "expected_pass_rate": {"type": "number"},
            "expected_cost_per_pass": {"type": "number"},
            "conditions": {"type": "array", "items": {"type": "string"},
                           "description": "Conditions to follow, e.g. 'stop after 3 losses in a week'"},
            "rationale": {"type": "string"},
        }, "required": ["firm_or_account", "risk_pct", "rationale"]},
    },
]


@dataclass
class AgentResult:
    answer: str
    steps: list = field(default_factory=list)        # [{"tool":..., "input":..., "output":...}]
    pending_plan: dict | None = None


class RiskAnalystAgent:
    def __init__(self, trades: pd.DataFrame, source_type: str = "backtest",
                 client=None, model: str = DEFAULT_MODEL, api_key: str | None = None):
        self.trades = trades
        self.source_type = source_type
        self.model = model
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.client = client
        self.history: list = []

    # ---------- tools: thin wrappers over the deterministic engine ----------
    def _run_tool(self, name: str, args: dict):
        t = self.trades
        if name == "get_performance_stats":
            n = args.get("last_n")
            return metrics.summarize(t.tail(n) if n else t)
        if name == "check_eligibility":
            r = eligibility.assess(t, self.source_type)
            return {"eligible": r.eligible, "confidence": r.confidence,
                    "checks": [asdict(c) for c in r.checks]}
        if name == "get_readiness_score":
            return asdict(readiness.score(t, self.source_type))
        if name == "run_challenge_simulation":
            firm = simulator.FirmRules(profit_target_pct=args["profit_target_pct"],
                                       max_drawdown_pct=args["max_drawdown_pct"],
                                       drawdown_type=args.get("drawdown_type", "static"),
                                       fee=args.get("fee", 0))
            risks = tuple(args.get("risk_levels_pct") or (0.25, 0.35, 0.45, 0.60))
            table = simulator.sizing_table(t["r_multiple"].to_numpy(float), firm,
                                           simulator.trades_per_month(t), risks=risks, runs=5000)
            return table.to_dict(orient="records")
        if name == "get_execution_quality":
            return execution.slippage_in_r(t).to_dict(orient="records") or "No execution data in this dataset."
        if name == "check_rule_breaks":
            return rules.check(t, last_n=args.get("last_n"))
        if name == "propose_plan":
            return "Plan sent to the trader for approval. It is NOT saved until they approve."
        return f"Unknown tool {name}"

    # ---------- the agent loop ----------
    def ask(self, question: str) -> AgentResult:
        self.history.append({"role": "user", "content": question})
        result = AgentResult(answer="")

        for _ in range(MAX_STEPS):
            resp = self.client.messages.create(model=self.model, max_tokens=1500,
                                               system=SYSTEM_PROMPT, tools=TOOLS,
                                               messages=self.history)
            self.history.append({"role": "assistant", "content": [_block_to_dict(b) for b in resp.content]})

            tool_calls = [b for b in resp.content if b.type == "tool_use"]
            if resp.stop_reason != "tool_use" or not tool_calls:
                result.answer = "\n".join(b.text for b in resp.content if b.type == "text").strip()
                return result

            tool_results = []
            for call in tool_calls:
                try:
                    output = self._run_tool(call.name, dict(call.input))
                    is_error = False
                except Exception as exc:              # let the model see and recover from errors
                    output, is_error = f"Tool error: {exc}", True
                if call.name == "propose_plan" and not is_error:
                    result.pending_plan = dict(call.input)
                result.steps.append({"tool": call.name, "input": dict(call.input), "output": output})
                tool_results.append({"type": "tool_result", "tool_use_id": call.id,
                                     "content": json.dumps(output, default=str), "is_error": is_error})
            self.history.append({"role": "user", "content": tool_results})

        result.answer = "Stopped after too many steps. Try a narrower question."
        return result


def _block_to_dict(block) -> dict:
    if hasattr(block, "model_dump"):
        return block.model_dump(exclude_none=True)
    if block.type == "text":
        return {"type": "text", "text": block.text}
    return {"type": "tool_use", "id": block.id, "name": block.name, "input": dict(block.input)}


def approve_plan(plan: dict, path: Path = PLANS_PATH) -> dict:
    """Human-in-the-loop: only called when the trader clicks Approve."""
    record = {**plan, "approved_at": datetime.now().isoformat(timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(path.read_text()) if path.exists() else []
    saved.append(record)
    path.write_text(json.dumps(saved, indent=2))
    return record


def load_plans(path: Path = PLANS_PATH) -> list:
    return json.loads(path.read_text()) if path.exists() else []
