"""Step 3 - Monte Carlo challenge simulator.

Resamples the trader's own R-multiples (bootstrap) thousands of times and
plays each sequence against a prop firm's rules.

Risk is a fixed % of the STARTING balance per trade (how most prop traders size),
so account equity in % = cumulative sum of (risk% x R).

Usage:
    python -m propedge.simulator --dataset 1 --target 8 --max-dd 7 --fee 540
    python -m propedge.simulator --dataset 1 --target 8 --max-dd 7 --fee 540 --risk 0.45
"""
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from propedge.db import connect
from propedge.metrics import load_trades


@dataclass
class FirmRules:
    name: str = "Generic 2-step phase 1"
    profit_target_pct: float = 8.0
    max_drawdown_pct: float = 7.0
    drawdown_type: str = "static"    # "static" or "trailing" (trails closed-trade high, EOD-style)
    max_trades: int = 200            # give up after this many trades (time limit proxy)
    fee: float = 540.0               # challenge price in $


def simulate(r_values: np.ndarray, rules: FirmRules, risk_pct: float,
             runs: int = 10_000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    draws = rng.choice(r_values, size=(runs, rules.max_trades), replace=True)
    equity = np.cumsum(draws * risk_pct, axis=1)          # % gain/loss vs start

    hit_target = equity >= rules.profit_target_pct
    if rules.drawdown_type == "trailing":
        peak = np.maximum.accumulate(np.maximum(equity, 0), axis=1)
        breached = (equity - peak) <= -rules.max_drawdown_pct
    else:
        breached = equity <= -rules.max_drawdown_pct

    never = rules.max_trades + 1
    first_pass = np.where(hit_target.any(1), hit_target.argmax(1), never)
    first_breach = np.where(breached.any(1), breached.argmax(1), never)

    passed = first_pass < first_breach
    failed = first_breach < first_pass
    timed_out = ~passed & ~failed

    pass_rate = passed.mean()
    trades_to_pass = first_pass[passed] + 1
    return {
        "risk_pct": round(risk_pct, 3),
        "pass_rate": round(float(pass_rate), 4),
        "breach_rate": round(float(failed.mean()), 4),
        "timeout_rate": round(float(timed_out.mean()), 4),
        "median_trades_to_pass": int(np.median(trades_to_pass)) if passed.any() else None,
        "p90_trades_to_pass": int(np.percentile(trades_to_pass, 90)) if passed.any() else None,
        "expected_attempts": round(1 / pass_rate, 2) if pass_rate > 0 else None,
        "expected_cost_per_pass": round(rules.fee / pass_rate, 2) if pass_rate > 0 else None,
    }


def golden_bullet_risk(r_values: np.ndarray, rules: FirmRules, wins_needed: int = 3) -> float:
    """Risk sized so ANY `wins_needed` wins clear the target, even at the smallest winning R."""
    smallest_win = r_values[r_values > 0].min()
    return rules.profit_target_pct / (wins_needed * smallest_win)


def sizing_table(r_values: np.ndarray, rules: FirmRules, trades_per_month: float,
                 risks=(0.25, 0.35, 0.45, 0.60), runs: int = 10_000) -> pd.DataFrame:
    plans = [(f"{r:.2f}%", r) for r in risks]
    plans.append(("Golden Bullet", golden_bullet_risk(r_values, rules)))
    rows = []
    for label, risk in plans:
        res = simulate(r_values, rules, risk, runs)
        res["plan"] = label
        med = res["median_trades_to_pass"]
        res["median_months_to_pass"] = round(med / trades_per_month, 1) if med else None
        rows.append(res)
    cols = ["plan", "risk_pct", "pass_rate", "breach_rate", "timeout_rate",
            "median_trades_to_pass", "median_months_to_pass", "expected_cost_per_pass"]
    return pd.DataFrame(rows)[cols]


def trades_per_month(trades: pd.DataFrame) -> float:
    months = (trades["open_time"].max() - trades["open_time"].min()).days / 30.44
    return len(trades) / months if months > 0 else float(len(trades))


def main():
    p = argparse.ArgumentParser(description="PropEdge Monte Carlo challenge simulator")
    p.add_argument("--dataset", type=int, required=True)
    p.add_argument("--target", type=float, default=8.0, help="profit target %%")
    p.add_argument("--max-dd", type=float, default=7.0, help="max drawdown %%")
    p.add_argument("--dd-type", choices=["static", "trailing"], default="static")
    p.add_argument("--fee", type=float, default=540.0)
    p.add_argument("--max-trades", type=int, default=200)
    p.add_argument("--risk", type=float, help="simulate one risk %% instead of the comparison table")
    p.add_argument("--runs", type=int, default=10_000)
    a = p.parse_args()

    trades = load_trades(connect(), a.dataset)
    r = trades["r_multiple"].to_numpy(float)
    rules = FirmRules(profit_target_pct=a.target, max_drawdown_pct=a.max_dd,
                      drawdown_type=a.dd_type, max_trades=a.max_trades, fee=a.fee)
    print(f"Rules: {a.target}% target, {a.max_dd}% {a.dd_type} DD, ${a.fee:g} fee, "
          f"{a.runs:,} runs, {len(r)} trades resampled\n")
    if a.risk:
        for k, v in simulate(r, rules, a.risk, a.runs).items():
            print(f"  {k:<24} {v}")
    else:
        with pd.option_context("display.width", 160, "display.max_columns", 20):
            print(sizing_table(r, rules, trades_per_month(trades), runs=a.runs).to_string(index=False))


if __name__ == "__main__":
    main()
