"""
Grid-search parameter sweep over the strategy's key knobs.

Motivation: a single backtest run with the hand-picked defaults in config.py
showed a deeply negative Sharpe (-11.56) and a large gamma-hedging drag
(hedge PnL of -$30k against +$36.9k of option PnL). Before concluding the
strategy has no edge, sweep the parameters that most plausibly explain that:
signal sensitivity (entry_z/exit_z), how tightly delta is hedged
(hedge threshold), position size (target_vega_usd), and the liquidity gate.

IMPORTANT — this is an in-sample sweep: every config is scored on the same
historical window it's picked from, so the "best" result is optimistically
biased (the classic backtest-overfitting trap). Treat this as a diagnostic /
sensitivity tool that narrows the search space, not as a validated result.
A real next step before trusting any winning config would be an
out-of-sample or walk-forward split.

Usage:
    python -m scripts.optimize_params
"""

import itertools
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.data_pipeline import load_full_chain, load_signal_data
from strategy.signal import run_signal_pipeline
from strategy.rules import run_rules
from strategy.sizing import VolSizer
from execution.delta_hedge import DeltaHedgeEngine
from backtest.engine import VolBacktest
from backtest.performace import compute_performance
from config import FULL_CHAIN_PATH, SIGNAL_DATA_PATH, default_config

# Quiet — this runs a couple hundred backtests, per-run INFO/WARNING logs
# (data gaps, stop-loss triggers) would otherwise flood the console.
logging.basicConfig(level=logging.ERROR)
print_logger = logging.getLogger("ParamSweep")
print_logger.setLevel(logging.INFO)
print_logger.addHandler(logging.StreamHandler())
print_logger.propagate = False

MIN_TRADES = 10  # ignore configs whose Sharpe is based on too few trades to trust

SIGNAL_GRID = {
    "entry_z": [1.0, 1.5, 2.0],
    "exit_z":  [0.25, 0.5, 0.75],
}
EXECUTION_GRID = {
    "hedge_threshold": [5.0, 15.0, 30.0],
    "target_vega_usd": [500.0, 1000.0],
    "min_liquidity":   [0.0, 0.3],
}

BASE_SIGNAL_CONFIG = {
    "symbol": "SPY", "window": 30, "signal_mode": "short_rich_vol",
    "w_spread_z": 0.45, "w_spread_pctile": 0.15, "w_skew": 0.10,
    "w_term_slope": 0.10, "w_regime": 0.10, "w_liquidity": 0.10,
}


def run_sweep() -> pd.DataFrame:
    base_cfg = default_config()

    print_logger.info("Loading cached data...")
    full_chain  = load_full_chain(FULL_CHAIN_PATH)
    signal_data = load_signal_data(SIGNAL_DATA_PATH)

    signal_combos = list(itertools.product(SIGNAL_GRID["entry_z"], SIGNAL_GRID["exit_z"]))
    exec_combos = list(itertools.product(
        EXECUTION_GRID["hedge_threshold"],
        EXECUTION_GRID["target_vega_usd"],
        EXECUTION_GRID["min_liquidity"],
    ))
    total = len(signal_combos) * len(exec_combos)
    print_logger.info(
        f"Sweeping {len(signal_combos)} signal configs x {len(exec_combos)} "
        f"execution configs = {total} backtests..."
    )

    rows = []
    t_start = time.time()
    done = 0

    for entry_z, exit_z in signal_combos:
        signal_cfg = {**BASE_SIGNAL_CONFIG, "entry_z": entry_z, "exit_z": exit_z}
        signals_df = run_signal_pipeline(signal_data, config=signal_cfg)

        for hedge_threshold, target_vega_usd, min_liquidity in exec_combos:
            rule_cfg  = replace(base_cfg.rule, min_liquidity=min_liquidity)
            sizer_cfg = replace(base_cfg.sizer, target_vega_usd=target_vega_usd)
            hedge_cfg = replace(base_cfg.hedge, threshold=hedge_threshold)

            executable = run_rules(df=signals_df, config=rule_cfg)
            sizer  = VolSizer(config=sizer_cfg)
            hedger = DeltaHedgeEngine(config=hedge_cfg)
            engine = VolBacktest(
                signals_df=executable, options_df=full_chain,
                sizer=sizer, config=base_cfg.backtest, hedger=hedger,
            )
            res_df = engine.run()
            done += 1

            if not res_df.empty:
                metrics = compute_performance(results=res_df)
                rows.append({
                    "entry_z": entry_z, "exit_z": exit_z,
                    "hedge_threshold": hedge_threshold,
                    "target_vega_usd": target_vega_usd,
                    "min_liquidity": min_liquidity,
                    "sharpe": metrics.get("sharpe", np.nan),
                    "calmar": metrics.get("calmar", np.nan),
                    "total_return_pct": metrics.get("total_return_pct", np.nan),
                    "max_drawdown_pct": metrics.get("max_drawdown_pct", np.nan),
                    "total_hedge_pnl": metrics.get("total_hedge_pnl", np.nan),
                    "total_option_pnl": metrics.get("total_option_pnl", np.nan),
                    "num_trades": metrics.get("num_trades", 0),
                    "win_rate_pct": metrics.get("win_rate_pct", np.nan),
                })

            if done % 20 == 0 or done == total:
                print_logger.info(f"  {done}/{total} backtests complete...")

    elapsed = time.time() - t_start
    grid_df = pd.DataFrame(rows)

    import os
    os.makedirs("logs", exist_ok=True)
    grid_df.to_csv("logs/param_sweep.csv", index=False)
    print_logger.info(f"Swept {total} configs in {elapsed:.1f}s. Full grid saved to logs/param_sweep.csv")

    return grid_df


def main() -> None:
    grid_df = run_sweep()

    valid = grid_df[grid_df["num_trades"] >= MIN_TRADES].copy()
    valid = valid.sort_values("sharpe", ascending=False)

    print("\n" + "=" * 70)
    print(f"  TOP CONFIGS BY SHARPE  (>= {MIN_TRADES} trades, {len(valid)}/{len(grid_df)} qualify)")
    print("=" * 70)
    if valid.empty:
        print("  No config produced enough trades to be trustworthy.")
    else:
        cols = ["entry_z", "exit_z", "hedge_threshold", "target_vega_usd", "min_liquidity",
                "sharpe", "calmar", "total_return_pct", "max_drawdown_pct", "num_trades", "win_rate_pct"]
        print(valid[cols].head(10).to_string(index=False))
        print()
        best = valid.iloc[0]
        print(f"Best: entry_z={best.entry_z}, exit_z={best.exit_z}, "
              f"hedge_threshold={best.hedge_threshold}, target_vega_usd={best.target_vega_usd}, "
              f"min_liquidity={best.min_liquidity}")
        print(f"  -> Sharpe {best.sharpe:.2f}, Return {best.total_return_pct:.2f}%, "
              f"MaxDD {best.max_drawdown_pct:.2f}%, Trades {int(best.num_trades)}")
    print("=" * 70)
    print("Reminder: this is an IN-SAMPLE sweep — validate any winning config")
    print("out-of-sample (a different date range) before trusting it further.\n")


if __name__ == "__main__":
    main()
