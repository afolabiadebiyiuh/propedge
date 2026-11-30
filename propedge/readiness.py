"""Trader Readiness Score - PropEdge tells the trader their level from evidence.

Score 0-100 from four components (25 pts each):
  evidence     - how many trades / years back the stats
  edge         - how far the 95% CI lower bound sits above zero
  consistency  - share of profitable years
  resilience   - worst drawdown relative to the average win (how survivable the edge is)

Level: Advanced >= 75 (and eligible), Intermediate >= 45 (and positive expectancy), else Beginner.
"""
from dataclasses import dataclass

import pandas as pd

from propedge.eligibility import assess
from propedge.metrics import summarize


@dataclass
class Readiness:
    score: int
    level: str
    components: dict
    advice: str


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def score(trades: pd.DataFrame, source_type: str = "backtest") -> Readiness:
    s = summarize(trades)
    if s["trades"] == 0:
        return Readiness(0, "Beginner", {}, "No trades yet. Start logging or backtesting.")

    gate = assess(trades, source_type)
    lo = s["expectancy_ci95"][0]
    lo = 0.0 if lo != lo else lo                          # NaN when n == 1
    yearly = trades.groupby(trades["open_time"].dt.year)["r_multiple"].sum()

    comps = {
        "evidence": 25 * (0.6 * _clip(s["trades"] / 200) + 0.4 * _clip(s["span_years"] / 5)),
        "edge": 25 * _clip(lo / 0.5),                     # lower bound of +0.5R earns full marks
        "consistency": 25 * float((yearly > 0).mean()),
        "resilience": 25 * _clip(1 - abs(s["max_drawdown_r"]) / (6 * max(s["avg_win_r"], 0.5))),
    }
    total = round(sum(comps.values()))

    if gate.eligible and total >= 75:
        level, advice = "Advanced", ("Edge is proven. Focus on scaling: run several accounts at once, "
                                     "watch pair correlation, and keep risk inside the simulator's safe range.")
    elif s["expectancy_r"] > 0 and total >= 45:
        level, advice = "Intermediate", ("You have an edge, but variance or a thin record can still fail a challenge. "
                                         "Use the simulator to pick risk, and follow your rules exactly.")
    else:
        level, advice = "Beginner", ("Not enough evidence of an edge yet. Keep backtesting and journaling "
                                     "before paying for a challenge.")

    return Readiness(total, level, {k: round(float(v), 1) for k, v in comps.items()}, advice)
