from execution.transaction_costs import CostConfig, TransactionalCostModel
from strategy.position import StraddlePosition
import pandas as pd
import numpy as np


class Portfolio:
    """
    Single-strategy portfolio ledger.

    Fill convention: option legs are booked at MID, and the half bid-ask
    spread is charged once, as an explicit cost, by TransactionalCostModel.
    (Earlier versions filled at bid/ask AND charged the half-spread, so the
    spread was paid twice and NAV drifted ~$6.6k below
    initial + option PnL + hedge PnL - costs.)  With one convention the
    ledger identity holds on every bar:

        NAV = initial_capital + cumulative_option_pnl + cumulative_hedge_pnl - cumulative_costs

    Parameters
    ----------
    initial_capital : starting NAV (cash)
    cost_config     : CostConfig | None
    multiplier      : option contract multiplier (default 100)
    """

    def __init__(self, initial_capital: float = 1_000_000.0, cost_config: CostConfig | None = None, multiplier: float = 100):
        self.initial_capital: float = initial_capital
        self.cost_config: CostConfig = cost_config
        self.multiplier: float = multiplier

        self._cost_model: TransactionalCostModel = TransactionalCostModel(cost_config or CostConfig())

        # Live state
        self.cash: float = initial_capital
        self.position: StraddlePosition | None = None
        self.shares: float = 0.0

        # Cumulative PnL buckets (realised)
        self._option_pnl: float = 0.0
        self._hedge_pnl: float = 0.0
        self._total_costs: float = 0.0

        # Greek attribution buckets (closed positions)
        self._delta_pnl = 0.0
        self._theta_pnl = 0.0
        self._vega_pnl = 0.0
        self._gamma_pnl = 0.0

        self._share_avg_cost: float = 0.0

        # NAV bookkeeping for trade-level PnL (option + hedge - costs).
        # last_nav is the NAV of the most recent mark_to_market snapshot;
        # entry_nav is the NAV just before the current position was opened.
        self.last_nav: float = initial_capital
        self.entry_nav: float | None = None

    # ── Options ───────────────────────────────────────────────────────────────

    def open_position(self, position: StraddlePosition, row: pd.Series) -> float:
        self.entry_nav = self.last_nav
        entry_cost = self._cost_model.option_open_cost(row, position.quantity, position.side)

        # Book at mid (position.entry_price is the straddle mid); the spread is in entry_cost.
        premium_flow = -position.side * position.entry_price * self.multiplier * position.quantity

        self.cash += premium_flow - entry_cost
        self._total_costs += entry_cost
        self.position = position
        return premium_flow - entry_cost

    def close_position(self, row: pd.Series) -> float:
        """Close the position at mid (current_price after the exit-bar MTM); spread is in close_cost."""
        if self.position is None:
            return 0.0
        pos = self.position
        close_cost = self._cost_model.option_close_cost(row, pos.quantity, pos.side)

        close_flow = pos.side * pos.quantity * self.multiplier * pos.current_price

        self.cash += close_flow - close_cost
        self._total_costs += close_cost
        self._option_pnl += pos.unrealized_pnl

        self._delta_pnl += pos.attribution.get("delta_pnl", 0.0)
        self._gamma_pnl += pos.attribution.get("gamma_pnl", 0.0)
        self._vega_pnl  += pos.attribution.get("vega_pnl",  0.0)
        self._theta_pnl += pos.attribution.get("theta_pnl", 0.0)
        self.position = None
        self.entry_nav = None
        return close_flow - close_cost

    # ── Hedge ─────────────────────────────────────────────────────────────────

    def apply_hedge(self, share_change: float, spot: float) -> float:
        """Execute a delta-hedge share trade (average-cost accounting)."""
        if share_change == 0.0:
            return 0.0

        cost = self._cost_model.equity_cost(share_change, spot)
        cash_flow = -share_change * spot
        new_shares = self.shares + share_change

        if abs(new_shares) < 1e-9:
            # Fully closed — realise everything
            self._hedge_pnl += self.shares * (spot - self._share_avg_cost)
            self._share_avg_cost = 0.0
            new_shares = 0.0
        elif self.shares == 0 or np.sign(share_change) == np.sign(self.shares):
            # Adding — re-average the cost basis
            total_cost_before = self.shares * self._share_avg_cost
            self._share_avg_cost = (total_cost_before + share_change * spot) / new_shares
        elif np.sign(new_shares) != np.sign(self.shares):
            # Flip through zero — realise the whole old position, new basis = spot
            self._hedge_pnl += self.shares * (spot - self._share_avg_cost)
            self._share_avg_cost = spot
        else:
            # Reducing (no flip) — realise the closed part, basis unchanged
            self._hedge_pnl += -share_change * (spot - self._share_avg_cost)

        self.shares = new_shares
        self.cash += cash_flow - cost
        self._total_costs += cost
        return cash_flow - cost

    # ── Valuation ─────────────────────────────────────────────────────────────

    def current_nav(self, spot: float) -> float:
        opt = (self.position.side * self.position.current_price * self.position.quantity * self.multiplier
               if self.position else 0.0)
        return self.cash + self.shares * spot + opt

    @property
    def trade_pnl(self) -> float:
        """PnL of the open trade since just before entry (option + hedge - costs), at the last mark."""
        if self.position is None or self.entry_nav is None:
            return 0.0
        return self.last_nav - self.entry_nav

    def mark_to_market(self, row: pd.Series) -> dict:
        """Update the option position with the latest MID prices and return a bar snapshot."""
        option_pnl_change = 0.0
        unrealized_opt_pnl = 0.0

        if self.position is not None:
            option_pnl_change = self.position.mark_to_market(row)
            unrealized_opt_pnl = self.position.unrealized_pnl

        spot = float(row.get("underlying_last", 0.0))
        unrealized_hedge_pnl = self.shares * (spot - self._share_avg_cost) if self.shares != 0.0 else 0.0
        nav = self.current_nav(spot)
        self.last_nav = nav

        if self.position is not None:
            open_delta = self.position.attribution.get("delta_pnl", 0.0)
            open_gamma = self.position.attribution.get("gamma_pnl", 0.0)
            open_vega  = self.position.attribution.get("vega_pnl",  0.0)
            open_theta = self.position.attribution.get("theta_pnl", 0.0)
        else:
            open_delta = open_gamma = open_vega = open_theta = 0.0

        return {
            "cash": self.cash,
            "nav": nav,
            "option_pnl_change": option_pnl_change,
            "cumulative_option_pnl": self._option_pnl + unrealized_opt_pnl,
            "cumulative_hedge_pnl": self._hedge_pnl + unrealized_hedge_pnl,
            "cumulative_costs": self._total_costs,
            "shares": self.shares,
            "has_position": self.position is not None,
            "trade_pnl": (nav - self.entry_nav) if (self.position is not None and self.entry_nav is not None) else 0.0,

            "cumulative_delta_pnl": self._delta_pnl + open_delta,
            "cumulative_gamma_pnl": self._gamma_pnl + open_gamma,
            "cumulative_vega_pnl":  self._vega_pnl  + open_vega,
            "cumulative_theta_pnl": self._theta_pnl + open_theta,
        }
