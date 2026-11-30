"""Agent tests with a scripted fake Claude client (no API key or network needed)."""
from types import SimpleNamespace as NS

import pandas as pd

from propedge.agent import RiskAnalystAgent, approve_plan, load_plans
from propedge.ingest import clean


def _tool(id_, name, inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def _text(t):
    return NS(type="text", text=t)


class FakeClient:
    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        content, stop = self.scripted.pop(0)
        return NS(content=content, stop_reason=stop)


def _trades():
    return clean(pd.read_csv("data/sample_trades.csv"))


def test_agent_chains_tools_and_holds_plan_for_approval():
    client = FakeClient([
        ([_tool("t1", "check_eligibility", {})], "tool_use"),
        ([_tool("t2", "run_challenge_simulation",
                {"profit_target_pct": 8, "max_drawdown_pct": 7, "drawdown_type": "static",
                 "fee": 540, "risk_levels_pct": [0.25, 0.45]}),
          _tool("t3", "check_rule_breaks", {"last_n": 20})], "tool_use"),
        ([_tool("t4", "propose_plan", {"firm_or_account": "Demo 100K", "risk_pct": 0.45,
                                       "rationale": "best cost per pass"})], "tool_use"),
        ([_text("Take it at 0.45% risk. Plan is waiting for your approval.")], "end_turn"),
    ])
    agent = RiskAnalystAgent(_trades(), client=client)
    res = agent.ask("Should I buy a 100K challenge?")

    assert [s["tool"] for s in res.steps] == ["check_eligibility", "run_challenge_simulation",
                                              "check_rule_breaks", "propose_plan"]
    assert res.steps[0]["output"]["eligible"] in (True, False)
    assert len(res.steps[1]["output"]) == 3            # 2 risk levels + Golden Bullet
    assert res.pending_plan["risk_pct"] == 0.45
    assert "approval" in res.answer
    # tool results were fed back to the model before its final answer
    assert agent.history[-2]["content"][0]["type"] == "tool_result"
    assert agent.history[-1]["role"] == "assistant"


def test_tool_errors_are_returned_not_raised():
    client = FakeClient([
        ([_tool("t1", "run_challenge_simulation", {"profit_target_pct": 8})], "tool_use"),
        ([_text("Need the drawdown limit.")], "end_turn"),
    ])
    res = RiskAnalystAgent(_trades(), client=client).ask("sim it")
    assert str(res.steps[0]["output"]).startswith("Tool error")


def test_plan_saved_only_on_approval(tmp_path):
    path = tmp_path / "plans.json"
    assert load_plans(path) == []
    approve_plan({"firm_or_account": "Demo", "risk_pct": 0.45, "rationale": "x"}, path)
    saved = load_plans(path)
    assert len(saved) == 1 and "approved_at" in saved[0]
