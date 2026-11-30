import numpy as np
import pandas as pd

from propedge.eligibility import assess
from propedge.simulator import FirmRules, golden_bullet_risk, simulate


def _trades(n, years, r_cycle):
    dates = pd.date_range("2020-01-01", periods=n, freq=pd.Timedelta(days=365.25 * years / n))
    r = np.resize(r_cycle, n)
    return pd.DataFrame({"open_time": dates, "r_multiple": r})


def test_gate_rejects_small_sample():
    res = assess(_trades(40, 4, [3.5, -1.0]), "verified")
    assert not res.eligible
    assert not res.checks[0].passed


def test_gate_accepts_strong_long_history_and_labels_backtest():
    res = assess(_trades(150, 4, [3.5, -1.0]), "backtest")
    assert res.eligible
    assert res.confidence.startswith("lower")


def test_gate_rejects_negative_edge():
    res = assess(_trades(150, 4, [1.0, -1.0, -1.0]), "verified")
    assert not res.eligible


def test_golden_bullet_risk_math():
    r = np.array([3.5, 7.0, -1.0])
    assert round(golden_bullet_risk(r, FirmRules(profit_target_pct=8)), 4) == round(8 / 10.5, 4)


def test_always_win_passes_always_lose_breaches():
    rules = FirmRules(profit_target_pct=8, max_drawdown_pct=7, max_trades=50)
    assert simulate(np.array([3.5]), rules, 1.0, runs=500)["pass_rate"] == 1.0
    assert simulate(np.array([-1.0]), rules, 1.0, runs=500)["breach_rate"] == 1.0


def test_trailing_is_harder_than_static():
    r = np.array([3.5, -1.0, -1.0, -0.28])
    static = simulate(r, FirmRules(drawdown_type="static"), 0.76, runs=5000)
    trailing = simulate(r, FirmRules(drawdown_type="trailing"), 0.76, runs=5000)
    assert trailing["pass_rate"] <= static["pass_rate"]
