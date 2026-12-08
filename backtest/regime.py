"""
Regime-conditional performance breakdown.

Buckets trades by the realized-vol regime at entry (strategy/signal.py's
`regime_score`, a contrarian tanh-transform of the realized-vol z-score —
positive means "low-vol regime", negative means "high-vol regime") and
reports per-bucket trade stats. Useful for spotting whether a strategy's
edge (or lack of it) is concentrated in a particular vol regime rather than
uniform across the whole backtest.
"""

import pandas as pd

from backtest.performance import extract_trades


def regime_breakdown(
    results: pd.DataFrame,
    signals_df: pd.DataFrame,
    n_buckets: int = 3,
    regime_col: str = "regime_score",
) -> pd.DataFrame:
    trades = extract_trades(results)
    if trades.empty or regime_col not in signals_df.columns:
        return pd.DataFrame()

    lookup = signals_df.drop_duplicates("quote_date").set_index("quote_date")[regime_col]
    trades = trades.copy()
    trades["entry_regime"] = trades["entry_date"].map(lookup)
    trades = trades.dropna(subset=["entry_regime"])
    if trades.empty:
        return pd.DataFrame()

    try:
        trades["bucket"] = pd.qcut(trades["entry_regime"], q=n_buckets, duplicates="drop")
    except ValueError:
        # Not enough distinct values to form n_buckets quantile bins
        return pd.DataFrame()

    rows = []
    for bucket, group in trades.groupby("bucket", observed=True):
        wins = group[group["pnl"] > 0]
        rows.append({
            "regime_bucket":     str(bucket),
            "n_trades":          len(group),
            "win_rate_pct":      round(len(wins) / len(group) * 100, 1),
            "total_pnl":         round(float(group["pnl"].sum()), 0),
            "avg_pnl":           round(float(group["pnl"].mean()), 0),
            "avg_holding_days":  round(float(group["holding_days"].mean()), 1),
        })

    return pd.DataFrame(rows)
