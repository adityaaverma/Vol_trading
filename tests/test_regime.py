import pandas as pd
import pytest

from backtest.regime import regime_breakdown


def test_regime_breakdown_buckets_trades_by_entry_regime():
    dates = pd.date_range("2024-01-01", periods=13, freq="D")
    results = pd.DataFrame({
        "date": dates,
        "has_position": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        "nav":          [100, 100, 105, 105, 95, 95, 110, 110, 90, 90, 120, 120, 80],
    })

    entry_dates = [dates[1], dates[3], dates[5], dates[7], dates[9], dates[11]]
    signals_df = pd.DataFrame({
        "quote_date": entry_dates,
        "regime_score": [-0.9, -0.5, -0.1, 0.2, 0.6, 0.9],
    })

    out = regime_breakdown(results, signals_df, n_buckets=3)

    assert len(out) == 3
    assert out["n_trades"].sum() == 6
    # bucket 1 = trades at regime -0.9, -0.5 -> pnl +5, -10 -> total -5
    assert out.iloc[0]["total_pnl"] == pytest.approx(-5.0)
    # bucket 3 = trades at regime 0.6, 0.9 -> pnl +30, -40 -> total -10
    assert out.iloc[2]["total_pnl"] == pytest.approx(-10.0)


def test_regime_breakdown_empty_when_no_trades():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    results = pd.DataFrame({"date": dates, "has_position": [0, 0, 0], "nav": [100, 100, 100]})
    signals_df = pd.DataFrame({"quote_date": dates, "regime_score": [0.1, 0.2, 0.3]})

    assert regime_breakdown(results, signals_df).empty


def test_regime_breakdown_empty_when_regime_column_missing():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    results = pd.DataFrame({
        "date": dates, "has_position": [0, 1, 1, 0], "nav": [100, 100, 110, 110],
    })
    signals_df = pd.DataFrame({"quote_date": dates})  # no regime_score column

    assert regime_breakdown(results, signals_df).empty
