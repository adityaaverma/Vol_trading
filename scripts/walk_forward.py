"""
Walk-forward (expanding-window) out-of-sample validation.

scripts/optimize_params.py grid-searches parameters and scores them on the
SAME historical window it picks from — a classic backtest-overfitting setup.
This script tests whether parameter selection actually transfers to unseen
data: for each fold, pick the best config using only the training window,
then evaluate that fixed, already-chosen config on the following (unseen)
test window. If out-of-sample performance is much worse than in-sample, that's
direct evidence the "best" config was fit to noise rather than a real edge.

Folds (over the 2010-01-04 -> 2023-12-29 SPY chain, expanding train window,
2-year out-of-sample test windows):

    Fold 1: train 2010-2013  test 2014-2015
    Fold 2: train 2010-2015  test 2016-2017
    Fold 3: train 2010-2017  test 2018-2019
    Fold 4: train 2010-2019  test 2020-2021
    Fold 5: train 2010-2021  test 2022-2023

Usage:
    python -m scripts.walk_forward
"""

import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.data_pipeline import load_full_chain, load_signal_data
from strategy.signal import run_signal_pipeline
from strategy.rules import run_rules, drop_inherited_state
from strategy.sizing import VolSizer
from execution.delta_hedge import DeltaHedgeEngine
from backtest.engine import VolBacktest
from backtest.performance import compute_performance
from config import FULL_CHAIN_PATH, SIGNAL_DATA_PATH, SIGNAL_CONFIG, default_config

logging.basicConfig(level=logging.ERROR)
log = logging.getLogger("WalkForward")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler())
log.propagate = False

MIN_TRAIN_TRADES = 3  # below this, a fold's Sharpe is too noisy to pick a winner from

ENTRY_Z_GRID = [1.0, 1.5, 1.75, 2.0]
EXIT_Z = 0.5
HEDGE_THRESHOLD_GRID = [15.0, 30.0]

BASE_SIGNAL_CONFIG = SIGNAL_CONFIG  # one definition, in config.py

FOLDS = [
    dict(train_start="2010-01-01", train_end="2013-12-31", test_start="2014-01-01", test_end="2015-12-31"),
    dict(train_start="2010-01-01", train_end="2015-12-31", test_start="2016-01-01", test_end="2017-12-31"),
    dict(train_start="2010-01-01", train_end="2017-12-31", test_start="2018-01-01", test_end="2019-12-31"),
    dict(train_start="2010-01-01", train_end="2019-12-31", test_start="2020-01-01", test_end="2021-12-31"),
    dict(train_start="2010-01-01", train_end="2021-12-31", test_start="2022-01-01", test_end="2023-12-29"),
]


def _slice_dates(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    mask = (df["quote_date"] >= pd.Timestamp(start)) & (df["quote_date"] <= pd.Timestamp(end))
    # The signal state machine ran on all history; don't let a fold start
    # inside a position that was entered before the fold.
    return drop_inherited_state(df[mask].reset_index(drop=True))


def _run_backtest(full_chain, signals_slice, hedge_threshold, base_cfg):
    if signals_slice.empty:
        return None, {}
    rule_cfg  = base_cfg.rule
    sizer_cfg = base_cfg.sizer
    hedge_cfg = replace(base_cfg.hedge, threshold=hedge_threshold)

    executable = run_rules(df=signals_slice, config=rule_cfg)
    sizer  = VolSizer(config=sizer_cfg)
    hedger = DeltaHedgeEngine(config=hedge_cfg)
    engine = VolBacktest(
        signals_df=executable, options_df=full_chain,
        sizer=sizer, config=base_cfg.backtest, hedger=hedger,
    )
    res_df = engine.run()
    if res_df.empty:
        return res_df, {}
    return res_df, compute_performance(results=res_df)


def run_walk_forward() -> pd.DataFrame:
    base_cfg = default_config()

    log.info("Loading cached data...")
    full_chain  = load_full_chain(FULL_CHAIN_PATH)
    signal_data = load_signal_data(SIGNAL_DATA_PATH)

    log.info(f"Precomputing signals for {len(ENTRY_Z_GRID)} entry_z values...")
    signals_by_entry_z = {}
    for entry_z in ENTRY_Z_GRID:
        signal_cfg = {**BASE_SIGNAL_CONFIG, "entry_z": entry_z, "exit_z": EXIT_Z}
        signals_by_entry_z[entry_z] = run_signal_pipeline(full_chain, config=signal_cfg)

    fold_rows = []
    for i, fold in enumerate(FOLDS, start=1):
        log.info(f"Fold {i}: train [{fold['train_start']}..{fold['train_end']}] "
                 f"-> test [{fold['test_start']}..{fold['test_end']}]")

        candidates = []
        for entry_z in ENTRY_Z_GRID:
            train_slice = _slice_dates(signals_by_entry_z[entry_z], fold["train_start"], fold["train_end"])
            for hedge_threshold in HEDGE_THRESHOLD_GRID:
                _, metrics = _run_backtest(full_chain, train_slice, hedge_threshold, base_cfg)
                if len(metrics) == 0:
                    continue
                candidates.append({
                    "entry_z": entry_z, "hedge_threshold": hedge_threshold,
                    "is_sharpe": metrics.get("sharpe", np.nan),
                    "is_trades": metrics.get("num_trades", 0),
                })

        cand_df = pd.DataFrame(candidates)
        # Zero-trade configs have an undefined (NaN) Sharpe and never win.
        cand_df = cand_df[cand_df["is_sharpe"].notna()]
        qualified = cand_df[cand_df["is_trades"] >= MIN_TRAIN_TRADES]
        pool = qualified if not qualified.empty else cand_df  # fallback if nothing qualifies
        if pool.empty:
            log.info(f"  No candidate produced any trades in-sample — skipping fold.")
            continue
        winner = pool.sort_values("is_sharpe", ascending=False).iloc[0]

        test_slice = _slice_dates(signals_by_entry_z[winner.entry_z], fold["test_start"], fold["test_end"])
        _, oos_metrics = _run_backtest(full_chain, test_slice, winner.hedge_threshold, base_cfg)

        fold_rows.append({
            "fold": i,
            "train_start": fold["train_start"], "train_end": fold["train_end"],
            "test_start": fold["test_start"], "test_end": fold["test_end"],
            "picked_entry_z": winner.entry_z, "picked_hedge_threshold": winner.hedge_threshold,
            "is_sharpe": winner.is_sharpe, "is_trades": int(winner.is_trades),
            "oos_sharpe": oos_metrics.get("sharpe", np.nan),
            "oos_return_pct": oos_metrics.get("total_return_pct", np.nan),
            "oos_trades": oos_metrics.get("num_trades", 0),
            "oos_max_dd_pct": oos_metrics.get("max_drawdown_pct", np.nan),
        })

    return pd.DataFrame(fold_rows)


def main() -> None:
    import os
    fold_df = run_walk_forward()
    os.makedirs("logs", exist_ok=True)
    fold_df.to_csv("logs/walk_forward_results.csv", index=False)

    print("\n" + "=" * 90)
    print("  WALK-FORWARD VALIDATION — per-fold in-sample pick vs out-of-sample result")
    print("=" * 90)
    if fold_df.empty:
        print("  No folds produced results.")
    else:
        cols = ["fold", "train_end", "test_start", "test_end", "picked_entry_z",
                "picked_hedge_threshold", "is_sharpe", "is_trades",
                "oos_sharpe", "oos_return_pct", "oos_trades"]
        print(fold_df[cols].to_string(index=False))
        print()
        mean_is  = fold_df["is_sharpe"].mean()
        mean_oos = fold_df["oos_sharpe"].mean()
        print(f"Mean in-sample Sharpe (winning config):     {mean_is:.2f}")
        print(f"Mean out-of-sample Sharpe (same config):    {mean_oos:.2f}")
        if mean_oos < mean_is - 0.5:
            print("-> Large IS/OOS gap: parameter selection does not transfer — the")
            print("   'best' config in optimize_params.py is likely fit to in-sample noise.")
        else:
            print("-> IS/OOS gap is modest given the sample sizes involved.")
    print("=" * 90)
    print("Full fold results saved to logs/walk_forward_results.csv\n")


if __name__ == "__main__":
    main()
