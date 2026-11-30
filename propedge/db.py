"""SQLite storage for PropEdge."""
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "propedge.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    source_type  TEXT NOT NULL CHECK (source_type IN ('verified', 'backtest')),
    file_name    TEXT,
    imported_at  TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS trades (
    trade_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id   INTEGER NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    symbol       TEXT NOT NULL,
    direction    TEXT CHECK (direction IN ('long', 'short')),
    open_time    TEXT NOT NULL,
    close_time   TEXT,
    entry_price  REAL,
    exit_price   REAL,
    stop_loss    REAL,
    volume       REAL,
    profit       REAL,          -- net P/L in account currency
    commission   REAL DEFAULT 0,
    swap         REAL DEFAULT 0,
    risk_amount  REAL,          -- $ risked at entry
    r_multiple   REAL NOT NULL, -- result in R after costs
    setup        TEXT,
    notes        TEXT,
    platform     TEXT,          -- e.g. Match Trader, TradeLocker, MT5
    slippage_pips REAL,         -- + = worse than requested, - = price improvement
    latency_ms   REAL           -- order round-trip time
);

CREATE INDEX IF NOT EXISTS idx_trades_dataset ON trades(dataset_id, open_time);
"""


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    # upgrade databases created before execution columns existed
    cols = {row[1] for row in conn.execute("PRAGMA table_info(trades)")}
    for col, typ in [("platform", "TEXT"), ("slippage_pips", "REAL"), ("latency_ms", "REAL")]:
        if col not in cols:
            conn.execute(f"ALTER TABLE trades ADD COLUMN {col} {typ}")
    return conn
