"""
Bootstrap confidence intervals for backtest performance metrics.

Trade counts in this backtest are small (tens, not thousands), so a single
point estimate for Sharpe/return isn't very informative on its own — a
couple of lucky or unlucky trades can swing it a lot. This module resamples
the trade and daily-return sequences (with replacement) to build an
empirical distribution and reports a confidence interval around each point
estimate, instead of a bare number.

Daily returns are not i.i.d.: a position lasts several days, so returns
cluster (long runs of zero while flat, bursts while a trade is open).
bootstrap_sharpe therefore uses a circular block bootstrap (blocks of
`block_len` consecutive days, default 10, about one holding period), which
keeps that clustering inside each resample. Treat the CI as an approximation
of "how much would this number move around", not an exact guarantee.
"""

import numpy as np
import pandas as pd

from backtest.performance import extract_trades, DEFAULT_RISK_FREE

DEFAULT_N_BOOT = 5000
DEFAULT_CI = 0.90
DEFAULT_SEED = 42


def bootstrap_trade_metrics(
    results: pd.DataFrame,
    n_boot: int = DEFAULT_N_BOOT,
    ci: float = DEFAULT_CI,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Bootstrap CI on total PnL and win rate, resampling trades with replacement."""
    trades = extract_trades(results)
    if trades.empty:
        return {}

    pnls = trades["pnl"].to_numpy()
    n = len(pnls)
    rng = np.random.default_rng(seed)

    idx = rng.integers(0, n, size=(n_boot, n))
    samples = pnls[idx]  # (n_boot, n)

    boot_total_pnl = samples.sum(axis=1)
    boot_win_rate = (samples > 0).mean(axis=1)

    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100

    return {
        "n_trades": n,
        "point_total_pnl": float(pnls.sum()),
        "ci_total_pnl": (float(np.percentile(boot_total_pnl, lo)),
                          float(np.percentile(boot_total_pnl, hi))),
        "point_win_rate_pct": float((pnls > 0).mean() * 100),
        "ci_win_rate_pct": (float(np.percentile(boot_win_rate, lo) * 100),
                             float(np.percentile(boot_win_rate, hi) * 100)),
        "pct_bootstrap_samples_profitable": float((boot_total_pnl > 0).mean() * 100),
        "confidence_level": ci,
        "n_boot": n_boot,
    }


def bootstrap_sharpe(
    results: pd.DataFrame,
    n_boot: int = DEFAULT_N_BOOT,
    ci: float = DEFAULT_CI,
    trading_days: int = 252,
    risk_free_rate: float = DEFAULT_RISK_FREE,
    seed: int = DEFAULT_SEED,
    block_len: int = 10,
) -> dict:
    """Circular-block bootstrap CI on the Sharpe ratio of daily excess returns."""
    daily_returns = results["nav"].pct_change().dropna().to_numpy()
    if len(daily_returns) < 2:
        return {}

    daily_rf = (1 + risk_free_rate) ** (1 / trading_days) - 1
    excess = daily_returns - daily_rf
    n = len(excess)
    block_len = max(1, min(int(block_len), n))
    rng = np.random.default_rng(seed)

    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]) % n   # circular blocks
    idx = idx.reshape(n_boot, -1)[:, :n]
    samples = excess[idx]  # (n_boot, n)

    stds  = samples.std(axis=1, ddof=1)
    means = samples.mean(axis=1)
    boot_sharpe = np.where(stds > 0, means / np.where(stds > 0, stds, 1.0) * np.sqrt(trading_days), np.nan)

    point_std = excess.std(ddof=1)
    point_sharpe = (excess.mean() / point_std * np.sqrt(trading_days)) if point_std > 0 else np.nan

    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100

    return {
        "point_sharpe": float(point_sharpe),
        "ci_sharpe": (float(np.nanpercentile(boot_sharpe, lo)), float(np.nanpercentile(boot_sharpe, hi))),
        "pct_bootstrap_samples_positive_sharpe": float(np.nanmean(boot_sharpe > 0) * 100),
        "confidence_level": ci,
        "n_boot": n_boot,
        "block_len": block_len,
    }
