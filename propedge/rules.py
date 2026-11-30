"""Journal rule checks - flags trades that broke the trader's own rules."""
from dataclasses import dataclass
from datetime import time

import pandas as pd


@dataclass
class TradingRules:
    window_start: time = time(9, 0)
    window_end: time = time(11, 5)
    max_trades_per_day: int = 1


def check(trades: pd.DataFrame, rules: TradingRules = TradingRules(), last_n: int | None = None) -> dict:
    df = trades.sort_values("open_time")
    if last_n:
        df = df.tail(last_n)
    t = df["open_time"].dt.time

    outside = df[(t < rules.window_start) | (t > rules.window_end)]
    per_day = df.groupby(df["open_time"].dt.date).size()
    overtrade_days = per_day[per_day > rules.max_trades_per_day]

    day_rank = df.groupby(df["open_time"].dt.date).cumcount()      # 0 = first trade of the day
    extra = df[day_rank >= rules.max_trades_per_day]

    broke = outside.index.union(extra.index)
    return {
        "trades_checked": len(df),
        "outside_time_window": len(outside),
        "outside_window_r": round(float(outside["r_multiple"].sum()), 2),
        "overtrading_days": len(overtrade_days),
        "extra_trades_beyond_daily_limit": len(extra),
        "trades_breaking_rules": len(broke),
        "rule_break_r": round(float(df.loc[broke, "r_multiple"].sum()), 2),
        "discipline_pct": round(100 * (1 - len(broke) / max(len(df), 1)), 1),
        "examples_outside_window": outside["open_time"].dt.strftime("%Y-%m-%d %H:%M").head(5).tolist(),
    }
