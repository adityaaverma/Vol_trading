import pandas as pd
import pytest

from strategy.sizing import SizerConfig, VolSizer


def test_vega_sizing_respects_notional_cap():
    row = pd.Series({
        "c_vega": 0.5, "p_vega": 0.5,
        "c_bid": 50.0, "c_ask": 50.0, "p_bid": 50.0, "p_ask": 50.0,
    })
    cfg = SizerConfig(
        mode="vega", target_vega_usd=100_000.0,
        max_contracts=2000.0, min_contracts=1.0,
        max_notional_pct=0.05, portfolio_value=1_000_000.0, multiplier=100,
    )
    sizer = VolSizer(cfg)

    qty = sizer.calculate_quantity(row)

    # raw vega-target sizing alone would ask for 1000 contracts; the 5%
    # notional cap on a $100 straddle premium should pull it down to 5.
    assert qty == pytest.approx(5.0)


def test_vega_sizing_respects_max_contracts_cap():
    row = pd.Series({
        "c_vega": 0.0005, "p_vega": 0.0005,
        "c_bid": 1.0, "c_ask": 1.0, "p_bid": 1.0, "p_ask": 1.0,
    })
    cfg = SizerConfig(
        mode="vega", target_vega_usd=1_000_000.0,
        max_contracts=50.0, min_contracts=1.0,
        max_notional_pct=1.0, portfolio_value=10_000_000.0, multiplier=100,
    )
    sizer = VolSizer(cfg)

    qty = sizer.calculate_quantity(row)

    assert qty <= 50.0


def test_zero_vega_falls_back_to_min_contracts():
    row = pd.Series({
        "c_vega": 0.0, "p_vega": 0.0,
        "c_bid": 1.0, "c_ask": 1.0, "p_bid": 1.0, "p_ask": 1.0,
    })
    cfg = SizerConfig(mode="vega", min_contracts=2.0)
    sizer = VolSizer(cfg)

    qty = sizer.calculate_quantity(row)

    assert qty == pytest.approx(2.0)


def test_kelly_sizing_scales_with_signal_strength():
    cfg = SizerConfig(
        mode="kelly", kelly_fraction=0.5, win_rate=0.6, avg_win_loss_ratio=1.5,
        max_contracts=100.0, min_contracts=1.0,
        max_notional_pct=1.0, portfolio_value=1_000_000.0,
    )
    sizer = VolSizer(cfg)
    row = pd.Series({"c_bid": 1.0, "c_ask": 1.0, "p_bid": 1.0, "p_ask": 1.0})

    qty_weak_signal = sizer.calculate_quantity(row, signal_strength=0.1)
    qty_strong_signal = sizer.calculate_quantity(row, signal_strength=5.0)

    assert qty_strong_signal > qty_weak_signal


def test_unsupported_mode_raises():
    cfg = SizerConfig(mode="bogus")  # type: ignore[arg-type]
    sizer = VolSizer(cfg)
    row = pd.Series({"c_bid": 1.0, "c_ask": 1.0, "p_bid": 1.0, "p_ask": 1.0})

    with pytest.raises(ValueError):
        sizer.calculate_quantity(row)
