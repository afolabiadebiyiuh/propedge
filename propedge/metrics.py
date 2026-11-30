"""Core performance stats, all measured in R after costs.

Usage:
    python -m propedge.metrics            # report on every dataset
    python -m propedge.metrics --dataset 1
"""
import argparse
import math

import numpy as np
import pandas as pd

from propedge.db import connect


def load_trades(conn, dataset_id=None) -> pd.DataFrame:
    q = "SELECT * FROM trades"
    params = ()
    if dataset_id is not None:
        q += " WHERE dataset_id = ?"
        params = (dataset_id,)
    df = pd.read_sql_query(q + " ORDER BY open_time", conn, params=params)
    df["open_time"] = pd.to_datetime(df["open_time"])
    return df


def max_streak(mask: np.ndarray) -> int:
    best = cur = 0
    for hit in mask:
        cur = cur + 1 if hit else 0
        best = max(best, cur)
    return best


def summarize(df: pd.DataFrame) -> dict:
    r = df["r_multiple"].to_numpy(dtype=float)
    n = len(r)
    if n == 0:
        return {"trades": 0}

    wins, losses = r[r > 0], r[r < 0]
    expectancy = r.mean()
    sd = r.std(ddof=1) if n > 1 else 0.0
    margin = 1.96 * sd / math.sqrt(n) if n > 1 else float("nan")

    equity = np.cumsum(r)
    drawdown = equity - np.maximum.accumulate(np.concatenate([[0], equity]))[1:]

    span_years = (df["open_time"].max() - df["open_time"].min()).days / 365.25
    yearly = df.groupby(df["open_time"].dt.year)["r_multiple"].sum()

    return {
        "trades": n,
        "first_trade": df["open_time"].min().date().isoformat(),
        "last_trade": df["open_time"].max().date().isoformat(),
        "span_years": round(span_years, 2),
        "win_rate": round(len(wins) / n, 4),
        "avg_win_r": round(wins.mean(), 3) if len(wins) else 0.0,
        "avg_loss_r": round(losses.mean(), 3) if len(losses) else 0.0,
        "expectancy_r": round(float(expectancy), 4),
        "expectancy_ci95": (round(float(expectancy - margin), 4), round(float(expectancy + margin), 4)),
        "profit_factor": round(wins.sum() / abs(losses.sum()), 3) if len(losses) else float("inf"),
        "total_r": round(r.sum(), 2),
        "max_drawdown_r": round(drawdown.min(), 2),
        "max_losing_streak": max_streak(r < 0),
        "max_winning_streak": max_streak(r > 0),
        "positive_years": f"{int((yearly > 0).sum())}/{len(yearly)}",
    }


def print_report(title: str, stats: dict):
    print(f"\n=== {title} ===")
    for k, v in stats.items():
        print(f"  {k:<20} {v}")


def main():
    p = argparse.ArgumentParser(description="PropEdge performance report")
    p.add_argument("--dataset", type=int)
    args = p.parse_args()
    conn = connect()
    datasets = pd.read_sql_query("SELECT * FROM datasets", conn)
    if args.dataset is not None:
        datasets = datasets[datasets["dataset_id"] == args.dataset]
    if datasets.empty:
        print("No datasets found. Import one first with: python -m propedge.ingest <file.csv> --name ...")
        return
    for _, d in datasets.iterrows():
        stats = summarize(load_trades(conn, d["dataset_id"]))
        print_report(f"#{d['dataset_id']} {d['name']} ({d['source_type']})", stats)


if __name__ == "__main__":
    main()
