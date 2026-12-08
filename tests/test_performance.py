import pandas as pd
import pytest

from backtest.performance import extract_trades, _trade_statistics


def _synthetic_results(dates, has_position, nav):
    return pd.DataFrame({
        "date": pd.to_datetime(dates),
        "has_position": has_position,
        "nav": nav,
    })


def test_extract_trades_reconstructs_two_closed_trades():
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    results = _synthetic_results(
        dates,
        has_position=[0, 1, 1, 0, 0, 1, 1, 0],
        nav=[100, 100, 120, 120, 120, 120, 100, 100],
    )

    trades = extract_trades(results)

    assert len(trades) == 2
    assert trades.loc[0, "pnl"] == pytest.approx(20.0)   # win
    assert trades.loc[0, "holding_days"] == 2
    assert trades.loc[1, "pnl"] == pytest.approx(-20.0)  # loss
    assert trades.loc[1, "holding_days"] == 2


def test_extract_trades_forces_exit_on_still_open_position():
    dates = pd.date_range("2024-02-01", periods=4, freq="D")
    results = _synthetic_results(dates, has_position=[0, 1, 1, 1], nav=[50, 50, 60, 70])

    trades = extract_trades(results)

    assert len(trades) == 1
    assert trades.loc[0, "pnl"] == pytest.approx(20.0)
    assert trades.loc[0, "exit_date"] == dates[-1]


def test_extract_trades_empty_when_no_position_ever_opened():
    dates = pd.date_range("2024-03-01", periods=3, freq="D")
    results = _synthetic_results(dates, has_position=[0, 0, 0], nav=[100, 100, 100])

    trades = extract_trades(results)

    assert trades.empty


def test_trade_statistics_win_rate_and_profit_factor():
    dates = pd.date_range("2024-01-01", periods=8, freq="D")
    results = _synthetic_results(
        dates,
        has_position=[0, 1, 1, 0, 0, 1, 1, 0],
        nav=[100, 100, 120, 120, 120, 120, 100, 100],
    )

    stats = _trade_statistics(results)

    assert stats["num_trades"] == 2
    assert stats["win_rate_pct"] == pytest.approx(50.0)
    assert stats["profit_factor"] == pytest.approx(1.0)  # gross_wins == gross_losses
