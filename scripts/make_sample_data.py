"""Generate fake demo trades (NOT real performance) so the pipeline can be tested.

~28% win rate, 1:3.5 partial / 1:7 full targets, BE trades at -0.28R,
about 3 trades per month from 2021 to 2026.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(5)
OUT = Path(__file__).resolve().parent.parent / "data" / "sample_trades.csv"

rows = []
for month in pd.date_range("2021-01-01", "2026-10-01", freq="MS"):
    for _ in range(rng.poisson(3)):
        day = month + pd.Timedelta(days=int(rng.integers(0, 27)),
                                   hours=int(rng.choice([8, 9, 10], p=[0.08, 0.5, 0.42])),
                                   minutes=int(rng.integers(0, 60)))
        roll = rng.random()
        if roll < 0.60:
            r = -1.0
        elif roll < 0.72:
            r = -0.28            # break-even after costs
        elif roll < 0.95:
            r = 3.5
        else:
            r = 7.0
        # fake execution data: TradeLocker slower with worse fills than Match Trader
        platform = rng.choice(["Match Trader", "TradeLocker", "MT5"], p=[0.45, 0.30, 0.25])
        latency = {"Match Trader": rng.normal(3, 1), "TradeLocker": rng.normal(420, 90),
                   "MT5": rng.normal(60, 20)}[platform]
        slip = {"Match Trader": rng.normal(-0.05, 0.15), "TradeLocker": rng.normal(0.6, 0.4),
                "MT5": rng.normal(0.15, 0.2)}[platform]
        rows.append({
            "Date": day,
            "Platform": platform,
            "Slippage": round(slip, 2),
            "Latency": round(max(latency, 0.5), 1),
            "Pair": rng.choice(["EURUSD", "EURGBP"]),
            "Side": rng.choice(["Buy", "Sell"]),
            "R": r,
            "Setup": rng.choice(["Pro", "Counter"]),
        })

pd.DataFrame(rows).to_csv(OUT, index=False)
print(f"Wrote {len(rows)} fake trades to {OUT}")
