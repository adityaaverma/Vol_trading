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
from execution.transactions_costs import CostConfig
from backtest.engine import BacktestConfig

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
