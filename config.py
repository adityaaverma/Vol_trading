"""
Single source of truth for strategy configuration.

Previously, BacktestConfig / RuleConfig / SizerConfig / HedgeConfig / CostConfig
each defined their own defaults across five different files, and
scripts/run_backtest.py re-specified most of them again with different values —
so there was no one place to see "what does the strategy actually run with."
This module composes the existing dataclasses (defined where they're used) into
one StrategyConfig, and default_config() is the single set of values the main
entry point (scripts/run_backtest.py) runs with.
"""

from dataclasses import dataclass, field

from strategy.rules import RuleConfig
from strategy.sizing import SizerConfig
from execution.delta_hedge import HedgeConfig
from execution.transaction_costs import CostConfig
from backtest.engine import BacktestConfig
from strategy.signal import DEFAULT_SIGNAL_CONFIG

# Signal settings the main entry point runs with.
#
# A tuned alternative (entry_z 0.75, short-vol only, contango gate) was chosen
# on 2010-2017 data only, where it improved Sharpe from 0.20 to 0.27. On the
# untouched 2018-2023 holdout it did WORSE than these defaults (-0.42 vs
# -0.16), so it was not adopted. Its two gates stay available as RuleConfig
# options (allow_long, short_requires_contango) and run_backtest flags
# (--short-only, --contango-gate).
SIGNAL_CONFIG = {**DEFAULT_SIGNAL_CONFIG, "entry_z": 1.5, "exit_z": 0.50}

# ── data paths ────────────────────────────────────────────────────────────────
RAW_DATA_PATH    = "data/SPY_ALL_YEARS_MASTER.parquet"
FULL_CHAIN_PATH  = "data/processed/full_chain.parquet"
SIGNAL_DATA_PATH = "data/processed/signal_data.parquet"


@dataclass
class StrategyConfig:
    rule:     RuleConfig     = field(default_factory=lambda: RuleConfig(
        execution_lag    = 1,
        min_liquidity    = 0.3,
        allow_flip       = False,
        max_holding_days = 21,   # force exit at 3 weeks to avoid DTE → 0 gaps
        cooldown_days    = 2,
        allow_long              = True,   # False = short-vol only (tested; see SIGNAL_CONFIG note)
        short_requires_contango = False,  # True = no short vol while 60d IV < 30d IV (tested; not adopted)
    ))
    sizer:    SizerConfig    = field(default_factory=lambda: SizerConfig(
        mode             = "vega",
        target_vega_usd  = 1000.0,
        max_notional_pct = 0.15,
    ))
    hedge:    HedgeConfig    = field(default_factory=lambda: HedgeConfig(
        mode      = "BAND",
        threshold = 30.0,
        rounding  = True,
    ))
    cost:     CostConfig     = field(default_factory=lambda: CostConfig(
        option_commission_per_contract = 0.65,
        equity_commission_per_share    = 0.005,
        sec_fee_rate                   = 8.0 / 1_000_000,
        fallback_spread                = 0.05,
    ))
    backtest: BacktestConfig = field(init=False)

    def __post_init__(self) -> None:
        self.backtest = BacktestConfig(
            initial_capital = 1_000_000.0,
            costConfig      = self.cost,
            stop_loss_pct   = 0.40,
            profit_take_pct = 0.50,
        )


def default_config() -> StrategyConfig:
    """The configuration scripts/run_backtest.py runs with."""
    return StrategyConfig()
