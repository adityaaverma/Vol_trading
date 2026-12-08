import numpy as np
import pandas as pd

# Sharpe convention
# -----------------
# The backtest NAV holds $1M of collateral that earns nothing inside the
# simulation, while a real account would hold it in T-bills. So NAV returns
# here are already returns *in excess of cash*. Subtracting a risk-free rate
# on top (the old default, 5%) charged rf without ever crediting it: with
# strategy vol of ~0.4%/yr that alone produced a Sharpe of about -11.6
# whatever the strategy did. The default is therefore rf = 0. Pass a nonzero
# rate only if the NAV you score already includes interest on cash.
DEFAULT_RISK_FREE = 0.0


def _ann_sharpe(excess: np.ndarray, trading_days: int) -> float:
    excess = excess[np.isfinite(excess)]
    if len(excess) < 2:
        return np.nan
    sd = excess.std(ddof=1)
    if not sd > 1e-15:
        return np.nan          # no variation (e.g. zero trades): Sharpe is undefined, not 0
    return float(excess.mean() / sd * np.sqrt(trading_days))


def _ann_sortino(excess: np.ndarray, trading_days: int) -> float:
    """Sortino with target 0: downside deviation over the FULL sample, sqrt(mean(min(r,0)^2))."""
    excess = excess[np.isfinite(excess)]
    if len(excess) < 2:
        return np.nan
    dd = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if not dd > 1e-15:
        return np.nan
    return float(excess.mean() / dd * np.sqrt(trading_days))


def compute_performance(results: pd.DataFrame, risk_free_rate: float = DEFAULT_RISK_FREE,
                        trading_days: int = 252) -> pd.Series:

    if len(results) == 0:
        return pd.Series(dtype=float)

    daily_returns = results['nav'].pct_change().dropna().to_numpy()
    nav = results['nav'].to_numpy()
    years = len(results) / trading_days

    total_return = (nav[-1] - nav[0]) / nav[0]
    cagr = (1 + total_return) ** (1 / max(years, 1e-9)) - 1 if years > 0 else 0.0
    ann_vol = daily_returns.std(ddof=1) * np.sqrt(trading_days) if len(daily_returns) > 1 else np.nan

    daily_rf = (1 + risk_free_rate) ** (1 / trading_days) - 1
    excess = daily_returns - daily_rf
    sharpe = _ann_sharpe(excess, trading_days)
    sortino = _ann_sortino(excess, trading_days)

    # Drawdown
    dd_series = results['drawdown'].to_numpy()
    max_dd = dd_series.min()
    calmar = cagr / abs(max_dd) if max_dd < -1e-9 else np.nan
    avg_dd = float(dd_series[dd_series < 0].mean()) if np.any(dd_series < 0) else np.nan

    trade_stats = _trade_statistics(results)

    # PnL attribution
    final_opt_pnl   = float(results["cumulative_option_pnl"].iloc[-1])
    final_hedge_pnl = float(results["cumulative_hedge_pnl"].iloc[-1])
    final_costs     = float(results["cumulative_costs"].iloc[-1])

    gross_pnl = final_hedge_pnl + final_opt_pnl
    # Costs as a share of gross PnL only means something when gross PnL is positive.
    cost_drag = final_costs / gross_pnl if gross_pnl > 0 else np.nan
    hedge_efficiency = abs(final_hedge_pnl / final_opt_pnl) if final_opt_pnl != 0 else np.nan

    def _r(x, k):
        return round(float(x), k) if x is not None and np.isfinite(x) else np.nan

    metrics = pd.Series({
        "total_return_pct":    _r(total_return * 100, 2),
        "total_pnl":           _r(nav[-1] - nav[0], 0),
        "cagr_pct":            _r(cagr * 100, 2),
        "ann_vol_pct":         _r(ann_vol * 100, 2),
        "sharpe":              _r(sharpe, 3),
        "sortino":             _r(sortino, 3),
        "calmar":              _r(calmar, 3),
        "max_drawdown_pct":    _r(max_dd * 100, 2),
        "avg_drawdown_pct":    _r(avg_dd * 100, 2),
        "total_option_pnl":    _r(final_opt_pnl, 0),
        "total_hedge_pnl":     _r(final_hedge_pnl, 0),
        "total_costs":         _r(final_costs, 0),
        "cost_drag_pct":       _r(cost_drag * 100, 2),
        "hedge_efficiency_x":  _r(hedge_efficiency, 2),
        **trade_stats,
    })
    return metrics


def extract_trades(results: pd.DataFrame) -> pd.DataFrame:
    """
    Per-trade records (entry_date, exit_date, pnl, holding_days) from a
    results_df's has_position/nav/date columns.

    A trade's PnL is measured from the NAV of the bar BEFORE entry, so it
    includes the entry half-spread and commissions (the entry bar's NAV is
    already net of them). The exit bar is the first flat bar, whose NAV is net
    of exit costs and the hedge unwind.
    """
    cols = ["entry_date", "exit_date", "pnl", "holding_days"]
    if "has_position" not in results.columns or results.empty:
        return pd.DataFrame(columns=cols)

    pos = results["has_position"].astype(int).to_numpy()
    pos_prev = np.concatenate([[0], pos[:-1]])
    nav = results["nav"].to_numpy()
    dates = pd.to_datetime(results["date"]).to_numpy()
    entry_idx = np.flatnonzero((pos == 1) & (pos_prev == 0))
    exit_idx = np.flatnonzero((pos_prev == 1) & (pos == 0))

    trades = []
    for e in entry_idx:
        base_nav = nav[e - 1] if e > 0 else nav[e]
        later = exit_idx[exit_idx > e]
        x = later[0] if len(later) else len(results) - 1   # open at the end: mark at the last bar
        trades.append({
            "entry_date": pd.Timestamp(dates[e]),
            "exit_date": pd.Timestamp(dates[x]),
            "pnl": float(nav[x] - base_nav),
            "holding_days": int((dates[x] - dates[e]).astype("timedelta64[D]").astype(int)),
        })
    return pd.DataFrame(trades, columns=cols)


def _trade_statistics(results: pd.DataFrame) -> dict:
    if "has_position" not in results.columns:
        return {}

    trades_df = extract_trades(results)
    if trades_df.empty:
        return {
            "num_trades":       0,
            "win_rate_pct":     np.nan,
            "avg_win":          np.nan,
            "avg_loss":         np.nan,
            "profit_factor":    np.nan,
            "avg_holding_days": np.nan,
        }

    wins = trades_df[trades_df['pnl'] > 0]['pnl']
    losses = trades_df[trades_df['pnl'] <= 0]['pnl']

    win_rate = len(wins) / len(trades_df)
    gross_losses = abs(losses.sum())
    pf = wins.sum() / gross_losses if gross_losses > 0 else np.nan

    return {
        "num_trades":        len(trades_df),
        "win_rate_pct":      round(win_rate * 100, 1),
        "avg_win":           round(float(wins.mean()) if len(wins) > 0 else 0, 0),
        "avg_loss":          round(float(losses.mean()) if len(losses) > 0 else 0, 0),
        "profit_factor":     round(pf, 2) if not np.isnan(pf) else np.nan,
        "avg_holding_days":  round(float(trades_df["holding_days"].mean()), 1),
    }
