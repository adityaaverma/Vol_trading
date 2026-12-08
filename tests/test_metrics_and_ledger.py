"""Tests for the Dec 2026 fixes: metric definitions, trade PnL baseline, ledger identity, rules edge cases."""
import numpy as np
import pandas as pd
import pytest

from backtest.performance import compute_performance, extract_trades
from backtest.portfolio import Portfolio
from execution.transaction_costs import CostConfig
from strategy.position import StraddlePosition
from strategy.rules import RuleConfig, drop_inherited_state, run_rules


def _results(nav, has_position=None):
    nav = np.asarray(nav, dtype=float)
    n = len(nav)
    peak = np.maximum.accumulate(nav)
    return pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="B"),
        "nav": nav,
        "drawdown": (nav - peak) / peak,
        "has_position": has_position if has_position is not None else [False] * n,
        "cumulative_option_pnl": 0.0, "cumulative_hedge_pnl": 0.0, "cumulative_costs": 0.0,
    })


def test_sharpe_uses_rf_zero_by_default():
    rng = np.random.default_rng(0)
    rets = rng.normal(0.0002, 0.001, 500)
    nav = 1_000_000 * np.cumprod(np.r_[1.0, 1 + rets])
    m = compute_performance(_results(nav))
    expected = rets.mean() / rets.std(ddof=1) * np.sqrt(252)
    assert m["sharpe"] == pytest.approx(expected, abs=1e-3)


def test_sharpe_is_nan_not_zero_for_flat_nav():
    m = compute_performance(_results([1_000_000.0] * 50))
    assert np.isnan(m["sharpe"])


def test_sortino_uses_full_sample_downside_deviation():
    rets = np.array([0.01, -0.01, 0.02, -0.005, 0.0, 0.01])
    nav = 100 * np.cumprod(np.r_[1.0, 1 + rets])
    m = compute_performance(_results(nav))
    dd = np.sqrt(np.mean(np.minimum(rets, 0) ** 2))
    assert m["sortino"] == pytest.approx(rets.mean() / dd * np.sqrt(252), rel=1e-3)


def test_trade_pnl_includes_entry_costs():
    # bar 1 opens the trade; its NAV (98) is already net of $2 entry costs
    res = _results([100, 98, 101, 103, 103], has_position=[0, 1, 1, 0, 0])
    trades = extract_trades(res)
    assert len(trades) == 1
    assert trades.loc[0, "pnl"] == pytest.approx(3.0)   # 103 - 100, not 103 - 98


def _row(c_bid, c_ask, p_bid, p_ask, spot, date):
    return pd.Series({"c_bid": c_bid, "c_ask": c_ask, "p_bid": p_bid, "p_ask": p_ask,
                      "c_iv": 0.2, "p_iv": 0.2, "c_delta": 0.5, "p_delta": -0.5,
                      "c_gamma": 0.05, "p_gamma": 0.05, "c_vega": 0.2, "p_vega": 0.2,
                      "c_theta": -0.05, "p_theta": -0.05, "underlying_last": spot,
                      "quote_date": pd.Timestamp(date), "strike": 100.0,
                      "expire_date": pd.Timestamp("2024-03-15"), "position": -1})


@pytest.mark.parametrize("side", [1, -1])
def test_ledger_identity_holds_and_spread_is_charged_once(side):
    cfg = CostConfig(option_commission_per_contract=0.0, option_min_ticket=0.0, option_slippage_pct=0.0,
                     equity_commission_per_share=0.0, equity_min_ticket=0.0, equity_slippage_pct=0.0,
                     sec_fee_rate=0.0, finra_taf_per_share=0.0)
    pf = Portfolio(initial_capital=10_000, cost_config=cfg)
    entry = _row(2.9, 3.1, 2.9, 3.1, 100, "2024-01-02")      # mid 3.0 per leg, half-spread 0.10 per leg
    pos = StraddlePosition(ticker="SPY", entry_date=entry["quote_date"], expiry=entry["expire_date"],
                           strike=100.0, side=side, quantity=1, entry_price=6.0, entry_spot=100.0)
    pf.open_position(pos, entry)
    exit_row = _row(2.9, 3.1, 2.9, 3.1, 100, "2024-01-03")     # unchanged market
    pos.mark_to_market(exit_row)
    pf.close_position(exit_row)
    # round trip in an unchanged market costs exactly the spread once: 2 legs x 2 sides x $0.10 x 100
    assert pf.cash == pytest.approx(10_000 - 40.0)
    assert pf._total_costs == pytest.approx(40.0)
    assert pf.cash == pytest.approx(10_000 + pf._option_pnl + pf._hedge_pnl - pf._total_costs)


def test_hedge_flip_through_zero_realises_old_position():
    pf = Portfolio(initial_capital=0.0, cost_config=CostConfig(equity_commission_per_share=0.0,
                   equity_min_ticket=0.0, equity_slippage_pct=0.0, sec_fee_rate=0.0, finra_taf_per_share=0.0))
    pf.apply_hedge(100, 10.0)     # long 100 @ 10
    pf.apply_hedge(-150, 12.0)    # sell 150 @ 12: realise +200, now short 50 @ 12
    assert pf._hedge_pnl == pytest.approx(200.0)
    assert pf._share_avg_cost == pytest.approx(12.0)
    pf.apply_hedge(50, 11.0)      # cover the short @ 11: +50
    assert pf._hedge_pnl == pytest.approx(250.0)
    assert pf.cash == pytest.approx(pf._hedge_pnl)


def _signals(sig):
    n = len(sig)
    return pd.DataFrame({"quote_date": pd.date_range("2024-01-01", periods=n, freq="B"),
                         "out": 0.0, "signal": sig, "signal_side": "", "signal_change": 0,
                         "liquidity_score": 1.0, "term_slope_raw": 0.01})


def test_opposite_signal_exits_instead_of_silent_flip():
    sig = [0, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1]
    out = run_rules(_signals(sig), RuleConfig(execution_lag=1, min_holding_days=5, cooldown_days=0,
                                              allow_flip=True, min_liquidity=0.0))
    # never a direct +1 -> -1 jump that the engine could not see
    assert not (out["trade_action"].abs() == 2).any()


def test_short_only_and_contango_gate():
    df = _signals([0, -1, -1, -1, 0, 1, 1, 1])
    out = run_rules(df, RuleConfig(execution_lag=0, min_holding_days=0, min_liquidity=0.0, allow_long=False))
    assert (out["position"] != 1).all()
    df.loc[:, "term_slope_raw"] = -0.01                       # backwardation everywhere
    out = run_rules(df, RuleConfig(execution_lag=0, min_holding_days=0, min_liquidity=0.0,
                                   short_requires_contango=True))
    assert (out["position"] != -1).all()


def test_drop_inherited_state_zeroes_leading_position_only():
    df = _signals([-1, -1, 0, -1, -1, 0])
    out = drop_inherited_state(df)
    assert out["signal"].tolist() == [0, 0, 0, -1, -1, 0]
