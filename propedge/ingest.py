"""Import trades from a CSV into the PropEdge database.

Usage:
    python -m propedge.ingest data/sample_trades.csv --name "EURUSD backtest" --source backtest
"""
import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from propedge.db import connect

# Accepted column names (lower-case) -> internal name
ALIASES = {
    "symbol": ["symbol", "pair", "instrument", "ticker"],
    "direction": ["direction", "type", "side", "position"],
    "open_time": ["open_time", "open time", "entry_time", "entry time", "date", "time"],
    "close_time": ["close_time", "close time", "exit_time", "exit time"],
    "entry_price": ["entry_price", "entry", "open price", "open_price"],
    "exit_price": ["exit_price", "exit", "close price", "close_price"],
    "stop_loss": ["stop_loss", "sl", "s/l", "s / l", "stop"],
    "volume": ["volume", "lots", "size", "lot"],
    "profit": ["profit", "pnl", "p/l", "net_profit", "net profit"],
    "commission": ["commission", "comm", "fees"],
    "swap": ["swap"],
    "risk_amount": ["risk_amount", "risk", "risk $", "risk_usd"],
    "r_multiple": ["r_multiple", "r", "rr", "r multiple", "result_r"],
    "setup": ["setup", "strategy", "model"],
    "notes": ["notes", "comment", "comments"],
    "platform": ["platform", "broker", "terminal"],
    "slippage_pips": ["slippage_pips", "slippage", "slip", "slippage (pips)"],
    "latency_ms": ["latency_ms", "latency", "latency (ms)", "exec_ms"],
}

DIRECTION_MAP = {"buy": "long", "long": "long", "b": "long",
                 "sell": "short", "short": "short", "s": "short"}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    lookup = {c.strip().lower(): c for c in df.columns}
    rename = {}
    for internal, options in ALIASES.items():
        for opt in options:
            if opt in lookup and lookup[opt] not in rename:
                rename[lookup[opt]] = internal
                break
    return df.rename(columns=rename)[list(set(rename.values()))]


def compute_r(df: pd.DataFrame) -> pd.Series:
    """R-multiple, in priority order: given column > profit/risk > prices/stop."""
    r = df["r_multiple"].astype(float) if "r_multiple" in df else pd.Series(np.nan, index=df.index)

    if {"profit", "risk_amount"} <= set(df.columns):
        net = df["profit"] + df.get("commission", 0) + df.get("swap", 0)
        r = r.fillna(net / df["risk_amount"].replace(0, np.nan))

    if {"entry_price", "exit_price", "stop_loss", "direction"} <= set(df.columns):
        sign = np.where(df["direction"] == "long", 1, -1)
        stop_dist = (df["entry_price"] - df["stop_loss"]).abs().replace(0, np.nan)
        r = r.fillna(sign * (df["exit_price"] - df["entry_price"]) / stop_dist)

    return r


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    missing = {"symbol", "open_time"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    if "direction" in df:
        df["direction"] = df["direction"].astype(str).str.strip().str.lower().map(DIRECTION_MAP)
    for col in ["entry_price", "exit_price", "stop_loss", "volume", "profit",
                "commission", "swap", "risk_amount", "r_multiple",
                "slippage_pips", "latency_ms"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["open_time", "close_time"]:
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    df["r_multiple"] = compute_r(df)
    before = len(df)
    df = df.dropna(subset=["open_time", "r_multiple"]).sort_values("open_time")
    dropped = before - len(df)
    if dropped:
        print(f"Skipped {dropped} row(s) with no date or no way to compute R.")
    return df.reset_index(drop=True)


def import_csv(path: str, name: str, source: str, conn: sqlite3.Connection) -> int:
    df = clean(pd.read_csv(path))
    cur = conn.execute(
        "INSERT INTO datasets (name, source_type, file_name) VALUES (?, ?, ?)",
        (name, source, Path(path).name),
    )
    dataset_id = cur.lastrowid
    out = df.copy()
    for col in ["open_time", "close_time"]:
        if col in out:
            out[col] = out[col].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["dataset_id"] = dataset_id
    out.to_sql("trades", conn, if_exists="append", index=False)
    conn.commit()
    print(f"Imported {len(out)} trades into dataset #{dataset_id} ({name}, {source}).")
    return dataset_id


def main():
    p = argparse.ArgumentParser(description="Import trades into PropEdge")
    p.add_argument("csv")
    p.add_argument("--name", required=True)
    p.add_argument("--source", choices=["verified", "backtest"], default="backtest")
    args = p.parse_args()
    import_csv(args.csv, args.name, args.source, connect())


if __name__ == "__main__":
    main()
