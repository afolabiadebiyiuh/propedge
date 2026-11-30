import pandas as pd

from propedge.ingest import clean
from propedge.metrics import summarize


def test_r_from_prices_and_stop():
    df = clean(pd.DataFrame({
        "Symbol": ["EURUSD", "EURUSD"],
        "Open Time": ["2024-01-02 09:30", "2024-01-03 09:30"],
        "Type": ["buy", "sell"],
        "Entry": [1.1000, 1.1000],
        "Exit": [1.1035, 1.1010],
        "SL": [1.0990, 1.1010],
    }))
    assert df["r_multiple"].round(2).tolist() == [3.5, -1.0]


def test_r_from_profit_and_risk_includes_costs():
    df = clean(pd.DataFrame({
        "pair": ["EURUSD"], "date": ["2024-01-02"],
        "profit": [100.0], "commission": [-5.0], "risk": [100.0],
    }))
    assert df["r_multiple"].iloc[0] == 0.95


def test_summary_numbers():
    df = pd.DataFrame({
        "open_time": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"]),
        "r_multiple": [-1.0, -1.0, 3.5, -0.28],
    })
    s = summarize(df)
    assert s["win_rate"] == 0.25
    assert s["max_losing_streak"] == 2
    assert s["max_drawdown_r"] == -2.0
    assert s["profit_factor"] == round(3.5 / 2.28, 3)
