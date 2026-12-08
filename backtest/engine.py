import pandas as pd
import numpy as np
from strategy.sizing import VolSizer
from execution.delta_hedge import DeltaHedgeEngine, HedgeAction
from strategy.position import PositionManager
from execution.transaction_costs import CostConfig, TransactionalCostModel
from typing import Optional
from dataclasses import dataclass, field
from backtest.portfolio import Portfolio
import logging

logger = logging.getLogger(__name__)

# IVs at or below this are vendor errors (the solver returned ~0 or negative),
# not real quotes — treat them as missing.
MIN_VALID_IV = 0.01


@dataclass
class BacktestConfig:
    initial_capital:    float          = 1_000_000.0
    costConfig:         CostConfig     = field(default_factory=CostConfig)
    multiplier:         float          = 100
    ticker:             str            = "SPY"

    # Risk management — fractions of the entry premium (0.40 = 40%), measured
    # on the TRADE's PnL (option + hedge - costs), not the option leg alone:
    # the hedge exists to cancel the option's direction, so a stop on the
    # option leg alone fires on directional noise the book is not exposed to.
    stop_loss_pct:      Optional[float] = 0.40
    profit_take_pct:    Optional[float] = 0.50

    # Preferred DTE window for contract selection at entry
    entry_dte_min:      int            = 25
    entry_dte_max:      int            = 55

    # full_chain only carries contracts with DTE >= 5. Exit while a real quote
    # still exists instead of drifting into carried-forward (stale) prices.
    min_exit_dte:       int            = 7


class VolBacktest:

    def __init__(
        self,
        signals_df: pd.DataFrame,
        options_df: pd.DataFrame,
        sizer:      VolSizer,
        hedger:     DeltaHedgeEngine,
        config:     BacktestConfig,
    ) -> None:

        self.signals_df = signals_df.sort_values("quote_date").reset_index(drop=True)

        # ── Build the options index ───────────────────────────────────────────
        self.options_df = options_df.copy()
        self.options_df["quote_date"]  = pd.to_datetime(self.options_df["quote_date"])
        self.options_df["expire_date"] = pd.to_datetime(self.options_df["expire_date"])
        self.options_df["strike"]      = self.options_df["strike"].astype(np.float64)
        self.options_df = (
            self.options_df
            .set_index(["quote_date", "strike", "expire_date"])
            .sort_index()
        )

        self.sizer   = sizer
        self.hedger  = hedger
        self.config = config if config is not None else BacktestConfig()

        self.cost_model       = TransactionalCostModel(self.config.costConfig)
        self.position_manager = PositionManager(ticker=self.config.ticker)
        self._portfolio       = Portfolio(
            initial_capital = self.config.initial_capital,
            cost_config     = self.config.costConfig,
            multiplier      = self.config.multiplier,
        )
        # Last valid c_iv/p_iv for the open position, carried forward on rows
        # whose IV is missing (the IV solver fails for some rows).
        self._last_valid_iv: Optional[dict] = None
        self.last_valid_contract: Optional[pd.Series] = None

    # ── Type-safe index lookup ─────────────────────────────────────────────────

    def _lookup(self, date: pd.Timestamp, strike: float, expiry) -> Optional[pd.Series]:
        """Exact (date, strike, expiry) lookup with all key parts coerced to the index dtypes."""
        key = (pd.Timestamp(date), float(strike), pd.Timestamp(expiry))
        try:
            row = self.options_df.loc[key]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            return row.copy()
        except KeyError:
            return None

    def _lookup_daily_chain(self, date: pd.Timestamp) -> pd.DataFrame:
        try:
            return self.options_df.xs(pd.Timestamp(date), level="quote_date").reset_index()
        except KeyError:
            return pd.DataFrame()

    # ── Entry helpers ──────────────────────────────────────────────────────────

    def _select_entry_row(self, daily_chain: pd.DataFrame, spot: float) -> Optional[pd.Series]:
        """
        Pick the expiry FIRST, then the strike within that expiry.

        Earlier versions chose the 0.5-delta strike across every expiry
        (DTE 5-120) and only then looked for an in-window expiry at that
        strike, so 12 of 29 baseline trades were off-ATM and some fell back to
        5-10 DTE weeklies. Now:
          1. expiry = the in-window expiry whose DTE is closest to the window midpoint;
          2. strike = within that expiry, call delta closest to 0.5
             (a delta-neutral straddle), falling back to nearest-to-spot when
             the deltas are missing or corrupt.
        No in-window expiry → no trade (never fall back to a short-dated weekly).
        """
        if daily_chain.empty or "dte" not in daily_chain.columns:
            return None

        dte = pd.to_numeric(daily_chain["dte"], errors="coerce")
        in_window = daily_chain[(dte >= self.config.entry_dte_min) & (dte <= self.config.entry_dte_max)]
        if in_window.empty:
            return None

        mid_dte = (self.config.entry_dte_min + self.config.entry_dte_max) / 2
        exp_dte = in_window.groupby("expire_date")["dte"].first()
        expiry  = (exp_dte - mid_dte).abs().idxmin()
        same_exp = in_window[in_window["expire_date"] == expiry]

        c_delta = pd.to_numeric(same_exp.get("c_delta"), errors="coerce") if "c_delta" in same_exp else None
        if c_delta is not None and c_delta.between(0.05, 0.95).any():
            valid = same_exp[c_delta.between(0.05, 0.95)]
            idx = (pd.to_numeric(valid["c_delta"]) - 0.5).abs().idxmin()
        else:
            idx = (same_exp["strike"] - spot).abs().idxmin()
        return same_exp.loc[idx].copy()

    def _fill_iv(self, contract_data: pd.Series) -> pd.Series:
        """
        Carry the last valid c_iv / p_iv forward when the current row's IV is
        missing or a vendor error (<= MIN_VALID_IV). Last known IV is a better
        approximation than zero for Greek attribution.
        """
        contract_data = contract_data.copy()
        for leg in ("c_iv", "p_iv"):
            v = contract_data.get(leg, np.nan)
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = np.nan
            if not np.isfinite(v) or v <= MIN_VALID_IV:
                contract_data[leg] = np.nan

        c_iv, p_iv = contract_data.get("c_iv"), contract_data.get("p_iv")
        if pd.notna(c_iv) and pd.notna(p_iv):
            self._last_valid_iv = {"c_iv": float(c_iv), "p_iv": float(p_iv)}
            return contract_data

        if self._last_valid_iv is not None:
            if pd.isna(c_iv):
                contract_data["c_iv"] = self._last_valid_iv["c_iv"]
            if pd.isna(p_iv):
                contract_data["p_iv"] = self._last_valid_iv["p_iv"]
        return contract_data

    def _expiry_settlement_row(self, pos, spot: float, date: pd.Timestamp) -> pd.Series:
        """Synthetic row that settles an expired straddle at intrinsic value (no spread)."""
        c_val = max(spot - float(pos.strike), 0.0)
        p_val = max(float(pos.strike) - spot, 0.0)
        return pd.Series({
            "c_bid": c_val, "c_ask": c_val, "p_bid": p_val, "p_ask": p_val,
            "c_iv": np.nan, "p_iv": np.nan,
            "c_delta": 0.0, "p_delta": 0.0, "c_gamma": 0.0, "p_gamma": 0.0,
            "c_vega": 0.0, "p_vega": 0.0, "c_theta": 0.0, "p_theta": 0.0,
            "underlying_last": spot, "quote_date": date,
            "_skip_attribution": True,
        })

    def _days_to_expiry(self, date: pd.Timestamp) -> Optional[int]:
        pos = self._portfolio.position
        if pos is None:
            return None
        try:
            return int((pd.Timestamp(pos.expiry) - pd.Timestamp(date)).days)
        except (TypeError, ValueError):
            return None

    # ── Exit ───────────────────────────────────────────────────────────────────

    def _close_open_position(self, date: pd.Timestamp, spot: float) -> None:
        pos = self._portfolio.position
        contract_data = self._lookup(date, pos.strike, pos.expiry)

        if contract_data is None:
            if pd.Timestamp(date) >= pd.Timestamp(pos.expiry):
                logger.warning(f"{date.date()}: contract K={pos.strike} exp={pd.Timestamp(pos.expiry).date()} "
                               f"expired — settling at intrinsic value.")
                contract_data = self._expiry_settlement_row(pos, spot, date)
            elif self.last_valid_contract is not None:
                # Should be rare now that min_exit_dte forces an exit while
                # quotes exist. The carried quote is stale: skip Greek
                # attribution so the stale Greeks are not multiplied against
                # today's real spot move.
                logger.warning(f"Data gap on exit: K={pos.strike} / exp={pos.expiry} not found on "
                               f"{date.date()}. Closing at the last known quote.")
                contract_data = self.last_valid_contract.copy()
                contract_data["_skip_attribution"] = True
            else:
                logger.warning(f"Data gap on exit: K={pos.strike} / exp={pos.expiry} not found on "
                               f"{date.date()} and no prior quote. Closing at the last mark.")
                half = pos.current_price / 2
                contract_data = pd.Series({
                    "c_bid": half, "c_ask": half, "p_bid": half, "p_ask": half,
                    "c_iv": np.nan, "p_iv": np.nan,
                    "c_delta": 0.0, "p_delta": 0.0, "c_gamma": 0.0, "p_gamma": 0.0,
                    "c_vega": 0.0, "p_vega": 0.0, "c_theta": 0.0, "p_theta": 0.0,
                    "_skip_attribution": True,
                })

        contract_data["underlying_last"] = spot
        contract_data["quote_date"] = date
        contract_data = self._fill_iv(contract_data)
        pos.mark_to_market(contract_data)
        self._portfolio.close_position(contract_data)

        if self._portfolio.shares != 0:
            self._portfolio.apply_hedge(-self._portfolio.shares, spot)

    # ── Main loop ──────────────────────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        results = []
        n_rows = len(self.signals_df)

        for i, signal_row in self.signals_df.iterrows():
            date      = pd.Timestamp(signal_row["quote_date"])
            spot      = float(signal_row.get("underlying_last", 0.0))
            just_exited = False
            is_last_bar = (i == n_rows - 1)

            # ── 1. Exit Logic ─────────────────────────────────────────────────
            if self._portfolio.position is not None:
                dte_left = self._days_to_expiry(date)
                near_expiry = dte_left is not None and dte_left <= self.config.min_exit_dte
                if near_expiry:
                    logger.info(f"{date.date()}: {dte_left} days to expiry — forced exit.")
                should_exit = (
                    signal_row.get("exit_flag", 0) == 1
                    or self._check_stop()
                    or near_expiry
                    or is_last_bar          # liquidate at the end of the run (pays exit costs)
                )
                if should_exit:
                    self._close_open_position(date, spot)
                    just_exited = True

            # ── 2. Entry Logic ────────────────────────────────────────────────
            if (self._portfolio.position is None and not is_last_bar
                    and signal_row.get("entry_flag", 0) == 1):
                raw_side = int(signal_row.get("position", 0))

                if raw_side not in [1, -1]:
                    logger.warning(f"Skipping entry on {date.date()}: invalid side {raw_side}.")
                else:
                    daily_chain = self._lookup_daily_chain(date)
                    entry_row = self._select_entry_row(daily_chain, spot) if not daily_chain.empty else None

                    if entry_row is not None:
                        entry_row = entry_row.copy()
                        entry_row["quote_date"]      = date
                        entry_row["underlying_last"] = spot
                        entry_row["position"]        = raw_side

                        qty = self.sizer.calculate_quantity(
                            entry_row,
                            abs(float(signal_row.get("out", 1.0))),
                        )
                        new_pos = self.position_manager.create_straddle(entry_row, qty)
                        self._last_valid_iv = None          # reset caches for the new position
                        self.last_valid_contract = None
                        self._fill_iv(entry_row)            # seed IV cache from the entry row
                        self._portfolio.open_position(new_pos, entry_row)
                    else:
                        logger.warning(f"No in-window contract for entry on {date.date()}.")

            # ── 3. Mark to Market ─────────────────────────────────────────────
            if self._portfolio.position is not None:
                pos = self._portfolio.position
                contract_data = self._lookup(date, pos.strike, pos.expiry)

                if contract_data is not None:
                    contract_data["underlying_last"] = spot
                    contract_data["quote_date"] = date
                    contract_data = self._fill_iv(contract_data)
                    self.last_valid_contract = contract_data.copy()
                    snap = self._portfolio.mark_to_market(contract_data)
                elif self.last_valid_contract is not None:
                    # Quote missing: hold the last price, and skip Greek
                    # attribution so stale Greeks are not multiplied against
                    # today's real spot move (that fabricated delta/gamma PnL).
                    logger.warning(f"MTM gap on {date.date()} for K={pos.strike}/{pos.expiry}: "
                                   f"holding the last known quote.")
                    carried = self.last_valid_contract.copy()
                    carried["underlying_last"] = spot
                    carried["quote_date"] = date
                    carried["_skip_attribution"] = True
                    snap = self._portfolio.mark_to_market(carried)
                else:
                    logger.warning(f"MTM gap on {date.date()}: no prior data to carry forward.")
                    snap = self._portfolio.mark_to_market(pd.Series({
                        "underlying_last": spot, "quote_date": date, "_skip_attribution": True}))
            else:
                snap = self._portfolio.mark_to_market(
                    pd.Series({"underlying_last": spot, "quote_date": date})
                )

            # ── 4. Delta Hedge ────────────────────────────────────────────────
            if self._portfolio.position is not None and not just_exited:
                hedge_action: HedgeAction = self.hedger.calculate_hedge_action(
                    current_shares    = self._portfolio.shares,
                    portfolio_delta   = self._portfolio.position.portfolio_delta,
                    spot              = spot,
                    is_closing        = False,
                )
                self._portfolio.apply_hedge(hedge_action.shares_to_trade, spot)
                # hedge costs change NAV after the snapshot was taken
                snap["nav"] = self._portfolio.current_nav(spot)
                snap["cash"] = self._portfolio.cash
                snap["shares"] = self._portfolio.shares
                snap["cumulative_costs"] = self._portfolio._total_costs
                if self._portfolio.entry_nav is not None:
                    snap["trade_pnl"] = snap["nav"] - self._portfolio.entry_nav
                self._portfolio.last_nav = snap["nav"]

            snap["date"]   = date
            snap["spot"]   = spot
            snap["signal"] = int(signal_row.get("signal", 0))
            snap["out"]    = float(signal_row.get("out", np.nan))
            results.append(snap)

        results_df = pd.DataFrame(results)
        if results_df.empty:
            return results_df
        return self._add_drawdown(results_df)

    # ── Risk guards ────────────────────────────────────────────────────────────

    def _check_stop(self) -> bool:
        """
        Stop-loss / profit-take on the trade's PnL at the previous close
        (option + hedge - costs since just before entry), as a fraction of the
        entry premium. Decided on yesterday's mark, executed at today's prices.
        """
        if self._portfolio.position is None:
            return False

        pos = self._portfolio.position
        entry_value = self.config.multiplier * pos.entry_price * pos.quantity
        if entry_value == 0:
            return False

        pnl_pct = self._portfolio.trade_pnl / entry_value

        if self.config.stop_loss_pct is not None and pnl_pct <= -self.config.stop_loss_pct:
            logger.info(f"Stop loss triggered at {pnl_pct * 100:.1f}% "
                        f"(threshold: -{self.config.stop_loss_pct * 100:.0f}%).")
            return True

        if self.config.profit_take_pct is not None and pnl_pct >= self.config.profit_take_pct:
            logger.info(f"Profit take triggered at {pnl_pct * 100:.1f}% "
                        f"(threshold: +{self.config.profit_take_pct * 100:.0f}%).")
            return True

        return False

    @staticmethod
    def _add_drawdown(df: pd.DataFrame) -> pd.DataFrame:
        """Peak-to-trough drawdown on NAV."""
        nav  = df["nav"].to_numpy()
        peak = np.maximum.accumulate(nav)
        df["drawdown"] = np.where(peak > 0, (nav - peak) / peak, 0.0)
        return df
