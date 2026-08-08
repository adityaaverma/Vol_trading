import pandas as pd

from strategy.rules import RuleConfig, run_rules


def _synthetic_signals(n: int, signal: int = 1, liquidity: float = 1.0) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "quote_date": dates,
        "out": [1.0] * n,
        "signal": [signal] * n,
        "signal_side": [signal] * n,
        "signal_change": [0] * n,
        "liquidity_score": [liquidity] * n,
    })


def test_liquidity_gate_blocks_all_entries_when_below_threshold():
    df = _synthetic_signals(5, signal=1, liquidity=0.1)
    cfg = RuleConfig(execution_lag=0, min_liquidity=0.5, allow_flip=True,
                      min_holding_days=0, max_holding_days=None, cooldown_days=0)

    result = run_rules(df, cfg)

    assert (result["position"] == 0).all()


def test_max_holding_days_forces_exit_then_allows_reentry():
    df = _synthetic_signals(10, signal=1, liquidity=1.0)
    cfg = RuleConfig(execution_lag=0, min_liquidity=0.0, allow_flip=True,
                      min_holding_days=0, max_holding_days=5, cooldown_days=0)

    result = run_rules(df, cfg)

    assert result.loc[4, "position"] == 1   # still within max holding window
    assert result.loc[5, "position"] == 0   # forced exit at day 5
    assert result.loc[6, "position"] == 1   # no cooldown -> immediate reentry


def test_cooldown_blocks_reentry_for_configured_days():
    df = _synthetic_signals(10, signal=1, liquidity=1.0)
    cfg = RuleConfig(execution_lag=0, min_liquidity=0.0, allow_flip=True,
                      min_holding_days=0, max_holding_days=5, cooldown_days=3)

    result = run_rules(df, cfg)

    assert result.loc[5, "position"] == 0   # forced exit at day 5
    assert result.loc[6, "position"] == 0   # cooldown (end_idx = 5 + 3 = 8)
    assert result.loc[7, "position"] == 0
    assert result.loc[8, "position"] == 0
    assert result.loc[9, "position"] == 1   # cooldown lifted


def test_disallowed_flip_suppresses_direct_reversal():
    df = _synthetic_signals(3, signal=1, liquidity=1.0)
    df.loc[1, "signal"] = -1  # attempt a same-day long -> short flip
    cfg = RuleConfig(execution_lag=0, min_liquidity=0.0, allow_flip=False,
                      min_holding_days=0, max_holding_days=None, cooldown_days=0)

    result = run_rules(df, cfg)

    # allow_flip=False zeroes the flip attempt before the stateful pass runs,
    # so the position simply holds at 0 that day rather than reversing.
    assert result.loc[1, "position"] == 0
