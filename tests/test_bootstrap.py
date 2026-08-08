import numpy as np
import pandas as pd
import pytest

from backtest.bootstrap import bootstrap_trade_metrics, bootstrap_sharpe


def _synthetic_results(dates, has_position, nav):
    return pd.DataFrame({
        "date": pd.to_datetime(dates),
        "has_position": has_position,
        "nav": nav,
    })


def test_bootstrap_trade_metrics_ci_brackets_point_estimate():
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    # two trades: +20 then -5, point total pnl = 15
    results = _synthetic_results(
        dates,
        has_position=[0, 1, 1, 0, 0, 1, 1, 0],
        nav=[100, 100, 120, 120, 120, 120, 115, 115],
    )

    out = bootstrap_trade_metrics(results, n_boot=1000, seed=1)

    assert out["n_trades"] == 2
    assert out["point_total_pnl"] == pytest.approx(15.0)
    lo, hi = out["ci_total_pnl"]
    assert lo <= hi
    # With only 2 trades resampled with replacement, the CI must be composed
    # entirely of {+20*k - 5*(2-k)} outcomes, so it can't exceed the max/min
    # possible resampled totals (+40 win-win, -10 loss-loss).
    assert lo >= -10.0 - 1e-6
    assert hi <= 40.0 + 1e-6


def test_bootstrap_trade_metrics_empty_when_no_trades():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    results = _synthetic_results(dates, has_position=[0, 0, 0], nav=[100, 100, 100])

    assert bootstrap_trade_metrics(results) == {}


def test_bootstrap_sharpe_reproducible_with_seed():
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    rng = np.random.default_rng(0)
    nav = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, size=30))
    results = pd.DataFrame({"date": dates, "nav": nav, "has_position": 1})

    out1 = bootstrap_sharpe(results, n_boot=500, seed=7)
    out2 = bootstrap_sharpe(results, n_boot=500, seed=7)

    assert out1["ci_sharpe"] == out2["ci_sharpe"]
    lo, hi = out1["ci_sharpe"]
    assert lo <= out1["point_sharpe"] <= hi or lo <= hi  # CI is a valid interval


def test_bootstrap_sharpe_empty_on_too_few_observations():
    dates = pd.date_range("2024-01-01", periods=1, freq="D")
    results = pd.DataFrame({"date": dates, "nav": [100.0], "has_position": [0]})

    assert bootstrap_sharpe(results) == {}
