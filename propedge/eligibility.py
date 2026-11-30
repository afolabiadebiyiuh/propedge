"""Step 2 - Eligibility gate.

PropEdge only serves traders who can prove a statistically real edge.
Each check returns pass/fail with the evidence, so the result is explainable.

Usage:
    python -m propedge.eligibility --dataset 1
"""
import argparse
from dataclasses import dataclass, field

import pandas as pd

from propedge.db import connect
from propedge.metrics import load_trades, summarize

MIN_TRADES = 100
MIN_YEARS = 3.0
MIN_POSITIVE_YEAR_SHARE = 2 / 3     # at least 2 of every 3 years profitable
MAX_SINGLE_YEAR_SHARE = 0.50        # no one year may supply over half the total R


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class EligibilityResult:
    eligible: bool
    confidence: str                  # "full", "lower (backtest only)" or "n/a"
    checks: list = field(default_factory=list)

    def report(self) -> str:
        lines = [f"ELIGIBLE: {'YES' if self.eligible else 'NO'}   confidence: {self.confidence}"]
        for c in self.checks:
            lines.append(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.detail}")
        return "\n".join(lines)


def assess(trades: pd.DataFrame, source_type: str) -> EligibilityResult:
    s = summarize(trades)
    checks = []

    checks.append(Check("Sample size", s["trades"] >= MIN_TRADES,
                        f"{s['trades']} trades (need {MIN_TRADES}+)"))

    if s["trades"] == 0:
        return EligibilityResult(False, "n/a", checks)

    checks.append(Check("Data history", s["span_years"] >= MIN_YEARS,
                        f"{s['span_years']} years (need {MIN_YEARS:g}+)"))

    lo, hi = s["expectancy_ci95"]
    checks.append(Check("Statistically positive edge", lo > 0,
                        f"expectancy {s['expectancy_r']}R, 95% CI [{lo}R, {hi}R] (lower bound must be > 0)"))

    yearly = trades.groupby(trades["open_time"].dt.year)["r_multiple"].sum()
    pos_share = (yearly > 0).mean()
    checks.append(Check("Consistent across years", pos_share >= MIN_POSITIVE_YEAR_SHARE,
                        f"{int((yearly > 0).sum())}/{len(yearly)} years profitable"))

    total = yearly.sum()
    top_share = yearly.max() / total if total > 0 else 1.0
    checks.append(Check("Not carried by one lucky year", top_share <= MAX_SINGLE_YEAR_SHARE,
                        f"best year ({yearly.idxmax()}) = {top_share:.0%} of total R"))

    eligible = all(c.passed for c in checks)
    confidence = ("full" if source_type == "verified" else "lower (backtest only)") if eligible else "n/a"
    return EligibilityResult(eligible, confidence, checks)


def main():
    p = argparse.ArgumentParser(description="PropEdge eligibility gate")
    p.add_argument("--dataset", type=int, required=True)
    args = p.parse_args()
    conn = connect()
    d = pd.read_sql_query("SELECT * FROM datasets WHERE dataset_id = ?", conn, params=(args.dataset,))
    if d.empty:
        print(f"No dataset #{args.dataset}.")
        return
    print(assess(load_trades(conn, args.dataset), d.iloc[0]["source_type"]).report())


if __name__ == "__main__":
    main()
