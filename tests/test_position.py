import numpy as np
import pandas as pd
import pytest

from strategy.position import StraddlePosition, PositionManager


def test_mark_to_market_updates_greeks_from_series_row():
    pos = StraddlePosition(
        ticker="SPY",
        entry_date=pd.Timestamp("2024-01-01"),
        expiry=pd.Timestamp("2024-01-05"),
        strike=500.0,
        side=1,
        quantity=1.0,
        entry_price=10.0,
        entry_spot=500.0,
    )
    pos.current_iv = 0.2

    row = pd.Series(
        {
            "c_bid": 1.0,
            "c_ask": 3.0,
            "p_bid": 1.0,
            "p_ask": 3.0,
            "underlying_last": 505.0,
            "c_delta": 0.25,
            "p_delta": 0.15,
            "c_vega": 2.0,
            "p_vega": 3.0,
            "c_theta": -1.0,
            "p_theta": -0.5,
            "c_gamma": 0.1,
            "p_gamma": 0.2,
            "c_iv": 0.2,
            "p_iv": 0.2,
        }
    )

    pnl = pos.mark_to_market(row)

    assert pnl == pytest.approx(-600.0)
    assert pos.delta == pytest.approx(0.4)
    assert pos.vega == pytest.approx(5.0)
    assert pos.theta == pytest.approx(-1.5)
    assert pos.gamma == pytest.approx(0.3)
    assert pos.current_price == pytest.approx(4.0)


def test_first_mark_to_market_does_not_double_count_theta():
    """Regression test: last_mtm_date used to be seeded to entry_date, so the
    first mark_to_market() call (same day as entry) floored days_elapsed to 1
    instead of 0, attributing a full day of theta decay on the entry bar."""
    pos = StraddlePosition(
        ticker="SPY",
        entry_date=pd.Timestamp("2024-01-01"),
        expiry=pd.Timestamp("2024-02-01"),
        strike=500.0,
        side=1,
        quantity=1.0,
        entry_price=10.0,
        entry_spot=500.0,
    )
    pos.theta = -2.0  # nonzero so a days_elapsed bug would be visible

    row = pd.Series({
        "quote_date": pd.Timestamp("2024-01-01"),  # same day as entry
        "c_bid": 5.0, "c_ask": 5.0, "p_bid": 5.0, "p_ask": 5.0,  # price unchanged
        "underlying_last": 500.0,                                # spot unchanged
        "c_iv": 0.2, "p_iv": 0.2,
        "c_delta": 0.0, "p_delta": 0.0,
        "c_vega": 0.0, "p_vega": 0.0,
        "c_theta": -1.0, "p_theta": -1.0,
        "c_gamma": 0.0, "p_gamma": 0.0,
    })
    pos.mark_to_market(row)

    assert pos.attribution["theta_pnl"] == pytest.approx(0.0)


def test_create_straddle_seeds_nan_not_zero_when_iv_missing():
    """Regression test: entry_iv used to default to 0.0 when neither leg had
    IV at entry, which is an impossible IV and corrupts the vega attribution
    the moment real IV appears (div = new_iv - 0.0 instead of no baseline)."""
    pm = PositionManager(ticker="SPY")
    entry_row = pd.Series({
        "quote_date": pd.Timestamp("2024-01-01"),
        "expire_date": pd.Timestamp("2024-02-01"),
        "strike": 500.0,
        "position": 1,
        "c_bid": 5.0, "c_ask": 5.2, "p_bid": 4.8, "p_ask": 5.0,
        "underlying_last": 500.0,
        "c_iv": np.nan, "p_iv": np.nan,
    })
    pos = pm.create_straddle(entry_row, quantity=1.0)

    assert np.isnan(pos.current_iv)


def test_vega_attribution_has_no_phantom_spike_when_iv_first_appears():
    """Regression test for the entry_iv=0.0 bug: once IV is genuinely missing
    at entry and stays missing for a bar, the first bar where real IV shows up
    must not attribute a full-magnitude vega swing with div = new_iv - 0.0."""
    pm = PositionManager(ticker="SPY")
    entry_row = pd.Series({
        "quote_date": pd.Timestamp("2024-01-01"),
        "expire_date": pd.Timestamp("2024-02-01"),
        "strike": 500.0,
        "position": 1,
        "c_bid": 5.0, "c_ask": 5.2, "p_bid": 4.8, "p_ask": 5.0,
        "underlying_last": 500.0,
        "c_iv": np.nan, "p_iv": np.nan,
    })
    pos = pm.create_straddle(entry_row, quantity=1.0)

    # Bar 1: IV still missing, but real (nonzero) Greeks are present so
    # self.vega gets refreshed to a nonzero value for bar 2's calc.
    bar1 = pd.Series({
        "quote_date": pd.Timestamp("2024-01-02"),
        "c_bid": 5.0, "c_ask": 5.2, "p_bid": 4.8, "p_ask": 5.0,
        "underlying_last": 500.0,
        "c_iv": np.nan, "p_iv": np.nan,
        "c_delta": 0.3, "p_delta": -0.3,
        "c_vega": 5.0, "p_vega": 5.0,
        "c_theta": -0.1, "p_theta": -0.1,
        "c_gamma": 0.01, "p_gamma": 0.01,
    })
    pos.mark_to_market(bar1)
    assert np.isnan(pos.current_iv)

    # Bar 2: real IV appears for the first time.
    bar2 = pd.Series({
        "quote_date": pd.Timestamp("2024-01-03"),
        "c_bid": 5.0, "c_ask": 5.2, "p_bid": 4.8, "p_ask": 5.0,
        "underlying_last": 500.0,
        "c_iv": 0.20, "p_iv": 0.20,
        "c_delta": 0.3, "p_delta": -0.3,
        "c_vega": 5.0, "p_vega": 5.0,
        "c_theta": -0.1, "p_theta": -0.1,
        "c_gamma": 0.01, "p_gamma": 0.01,
    })
    pos.mark_to_market(bar2)

    assert pos.attribution["vega_pnl"] == pytest.approx(0.0)
    assert pos.current_iv == pytest.approx(0.20)
