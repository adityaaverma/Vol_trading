"""
Bootstrap confidence intervals for backtest performance metrics.

Trade counts in this backtest are small (tens, not thousands), so a single
point estimate for Sharpe/return isn't very informative on its own — a
couple of lucky or unlucky trades can swing it a lot. This module resamples
the trade and daily-return sequences (with replacement) to build an
empirical distribution and reports a confidence interval around each point
estimate, instead of a bare number.

Caveat: daily-return resampling assumes returns are i.i.d., which ignores
autocorrelation from multi-day holding periods. Treat the Sharpe CI as an
approximation of "how much would this number move around," not a
textbook-exact statistical guarantee.
"""

import numpy as np
import pandas as pd

from backtest.performace import extract_trades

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
    risk_free_rate: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Bootstrap CI on the Sharpe ratio, resampling daily excess returns with replacement."""
    daily_returns = results["nav"].pct_change().dropna().to_numpy()
    if len(daily_returns) < 2:
        return {}

    daily_rf = (1 + risk_free_rate) ** (1 / trading_days) - 1
    excess = daily_returns - daily_rf
    n = len(excess)
    rng = np.random.default_rng(seed)

    idx = rng.integers(0, n, size=(n_boot, n))
    samples = excess[idx]  # (n_boot, n)

    stds  = samples.std(axis=1)
    means = samples.mean(axis=1)
    boot_sharpe = np.where(stds > 0, means / stds * np.sqrt(trading_days), 0.0)

    point_std = excess.std()
    point_sharpe = (excess.mean() / point_std * np.sqrt(trading_days)) if point_std > 0 else 0.0

    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100

    return {
        "point_sharpe": float(point_sharpe),
        "ci_sharpe": (float(np.percentile(boot_sharpe, lo)), float(np.percentile(boot_sharpe, hi))),
        "pct_bootstrap_samples_positive_sharpe": float((boot_sharpe > 0).mean() * 100),
        "confidence_level": ci,
        "n_boot": n_boot,
    }
