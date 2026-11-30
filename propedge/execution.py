"""Execution quality tracking - how much each platform costs you in fills.

Needs optional columns: platform, slippage_pips (+ = worse fill), latency_ms.
"""
import pandas as pd


def by_platform(trades: pd.DataFrame, pip_value_per_lot: float = 10.0) -> pd.DataFrame:
    """Per-platform slippage and latency summary.

    pip_value_per_lot: $ per pip per standard lot (10 for EURUSD-style pairs).
    """
    if "platform" not in trades or trades["platform"].isna().all():
        return pd.DataFrame()

    df = trades.dropna(subset=["platform"]).copy()
    agg = {"trades": ("platform", "size")}
    if "slippage_pips" in df and df["slippage_pips"].notna().any():
        agg.update(avg_slippage_pips=("slippage_pips", "mean"),
                   worst_slippage_pips=("slippage_pips", "max"),
                   pct_negative_fills=("slippage_pips", lambda x: (x > 0).mean()))
    if "latency_ms" in df and df["latency_ms"].notna().any():
        agg.update(median_latency_ms=("latency_ms", "median"),
                   p95_latency_ms=("latency_ms", lambda x: x.quantile(0.95)))

    out = df.groupby("platform").agg(**agg)
    if "avg_slippage_pips" in out:
        out["cost_per_lot_usd"] = out["avg_slippage_pips"] * pip_value_per_lot
        out = out.sort_values("avg_slippage_pips")
    return out.round(2).reset_index()


def slippage_in_r(trades: pd.DataFrame, typical_stop_pips: float = 6.0) -> pd.DataFrame:
    """Slippage as a share of risk: on a 6-pip stop, 0.6 pips of slippage = 0.1R per trade."""
    t = by_platform(trades)
    if t.empty or "avg_slippage_pips" not in t:
        return t
    t["avg_slippage_r"] = (t["avg_slippage_pips"] / typical_stop_pips).round(3)
    return t[["platform", "trades", "avg_slippage_pips", "avg_slippage_r"]]
