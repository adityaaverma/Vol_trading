import numpy as np
import pandas as pd
from dataclasses import dataclass
import logging

logger=logging.getLogger(__name__)

REQUIRED_COLS=['quote_date','out','signal','signal_side','signal_change']
@dataclass
class RuleConfig:
    execution_lag: int = 1          # daily EOD signal -> trade next day
    min_liquidity: float = 0.5      # block trades below this score
    allow_flip: bool = True         # allow short -> long directly if signal changes
    min_holding_days: int = 5
    max_holding_days: int | None = 21
    cooldown_days: int = 0
    allow_long: bool = True         # take long-vol (buy straddle) signals
    allow_short: bool = True        # take short-vol (sell straddle) signals
    # Only hold short vol while the ATM term structure is in contango
    # (60-day IV > 30-day IV, i.e. signal column term_slope_raw > 0).
    # Backwardation is the market pricing near-term stress, which is when
    # short straddles take their largest losses.
    short_requires_contango: bool = False
    # Cost-aware gate: only trade when the expected edge is at least this many
    # times the round-trip cost (see edge_covers_cost). None = off.
    min_edge_to_cost: float | None = None

class VolTradeRules:
    def __init__(self,config:RuleConfig):
        self.config=config

    def validate(self,df:pd.DataFrame)->None:
        missing=[c for c in REQUIRED_COLS if c  not in df.columns]
        if missing:
            raise ValueError(f"backtest cannot proceed: missing critical columns: {missing}")
        

    def apply(self,df:pd.DataFrame)->pd.DataFrame:
        out=df.copy()
        self.validate(out)
        out=out.sort_values('quote_date').reset_index(drop=True)

        # 1. Vectorized liquidity Gate
        # Instituional trade: if market is too thin we simply do not trade
        raw_position=out['signal'].fillna(0).astype(int)
        low_liq_mask=pd.Series(False,index=out.index)
        if "liquidity_score" in out.columns:
            low_liq_mask=out['liquidity_score']<self.config.min_liquidity
            if low_liq_mask.any():
                logger.info(f"Liquidity gate supressed trades on {low_liq_mask.sum()} bars.")
        
        # Direction gates: drop the sides the strategy does not trade
        if not self.config.allow_long:
            raw_position[raw_position == 1] = 0
        if not self.config.allow_short:
            raw_position[raw_position == -1] = 0
        if self.config.short_requires_contango:
            if "term_slope_raw" not in out.columns:
                raise ValueError("short_requires_contango needs the signal column 'term_slope_raw'")
            backwardation = ~(pd.to_numeric(out["term_slope_raw"], errors="coerce") > 0)
            raw_position[(raw_position == -1) & backwardation] = 0

        if self.config.min_edge_to_cost is not None:
            ok = edge_covers_cost(out, self.config.min_edge_to_cost).reindex(out.index).fillna(False).astype(bool)
            raw_position[(raw_position != 0) & ~ok] = 0

        #vectorized flip gaurd
        if not self.config.allow_flip:
            prev_raw=raw_position.shift(1).fillna(0).astype(int)
            flip_mask=((prev_raw==1) & (raw_position==-1)) | ((prev_raw==-1) & (raw_position==1))
            raw_position[flip_mask]=0   
        
        executed_position=raw_position.shift(self.config.execution_lag).fillna(0).astype(int)
        low_liq_shifted=low_liq_mask.shift(self.config.execution_lag).fillna(False)
        final_position=self._apply_stateful_rules(out,executed_position,low_liq_shifted)

        out['position']=final_position
        out['position_prev']=out['position'].shift(1).fillna(0).astype(int)
        out['entry_flag']=((out['position_prev']==0) & (out['position']!=0)).astype(int)
        out['exit_flag']=((out['position_prev']!=0) & (out['position']==0)).astype(int)
        out['trade_action']=(out['position']-out['position_prev']).astype(int)

        out['active']=(out['position']!=0).astype(int)

        return out
    
    def _apply_stateful_rules(self,df:pd.DataFrame, executed:pd.Series,low_liq_mask:pd.Series)->pd.Series:
        """
        enforces path dependent logic:
        cooldown: no new entries after N days of exit
        max Holding: Foorces close if we've held same contract for too long
        """

        dates=pd.to_datetime(df['quote_date']).to_numpy()
        pos_arr=executed.to_numpy().copy()
        liq_blocked=low_liq_mask.to_numpy()
        
        current_pos=0
        entry_date=None
        cooldown_end_idx=-1

        for i in range(len(pos_arr)):

            desired=pos_arr[i]
            #Cooldown check
            if i<=cooldown_end_idx and desired!=0 and current_pos==0:
                desired=0
            
            #liquidity - gate
            if current_pos==0 and desired!=0 and liq_blocked[i]:
                desired=0

            #Max holding check
            if current_pos!=0 and entry_date is not None:
                days_held=(dates[i]-entry_date).astype('timedelta64[D]').astype(int)
                if self.config.max_holding_days and self.config.max_holding_days<=days_held:
                    logger.debug(f"max holding dates resched at index {i}. Forcing exit")
                    desired=0
                if self.config.min_holding_days and days_held < self.config.min_holding_days:
                    desired = current_pos # suppress early exit

            # State transition Machines
            # Entry
            if current_pos==0 and desired!=0:
                current_pos=desired
                entry_date=dates[i]

            # Exit
            elif current_pos!=0 and desired==0:
                current_pos=0
                entry_date=None
                cooldown_end_idx=i+self.config.cooldown_days
            
            # Opposite side requested. The engine acts only on entry_flag /
            # exit_flag, so a direct +1 -> -1 flip (both flags 0) used to leave
            # the engine holding the OLD side while the rules held the new one.
            # Treat it as an exit; the new side can enter after the cooldown.
            elif current_pos!=0 and desired!=current_pos:
                desired=0
                current_pos=0
                entry_date=None
                cooldown_end_idx=i+self.config.cooldown_days

            pos_arr[i]=desired
        
        return pd.Series(pos_arr,index=executed.index,dtype=int)

            

def edge_covers_cost(signals: pd.DataFrame, ratio: float) -> pd.Series:
    """
    Cost-aware gate: True on days where a straddle's expected edge is at least
    `ratio` times its round-trip trading cost.

    Per-day columns available (the ATM straddle in the expiry nearest 30 DTE):
      iv, rv                     annualised vols as decimals (0.15 = 15%)
      spread                     iv - rv
      c_vega, p_vega             $ per 1 vol point, per share (x100 for one contract)
      c_bid, c_ask, p_bid, p_ask quotes for that straddle
      dte                        days to expiry

    Returns a boolean Series aligned with signals.index.
    """
    # TODO(human): estimate edge vs round-trip cost per straddle and compare with `ratio`.
    raise NotImplementedError("edge_covers_cost: implement the cost-aware gate")


def drop_inherited_state(signals: pd.DataFrame) -> pd.DataFrame:
    """
    For a date-sliced signal frame: the signal state machine ran on the full
    history, so a slice can start in the middle of a position that was entered
    before the slice. Zero that leading run so the slice's first trade starts
    from a fresh entry signal instead of entering stale on the first bar.
    """
    out = signals.sort_values("quote_date").reset_index(drop=True).copy()
    sig = out["signal"].fillna(0).astype(int).to_numpy()
    first_flat = np.flatnonzero(sig == 0)
    cut = first_flat[0] if len(first_flat) else len(sig)
    out.loc[: cut - 1, "signal"] = 0
    return out


def run_rules(df: pd.DataFrame, config: RuleConfig | None = None) -> pd.DataFrame:
    rules = VolTradeRules(config or RuleConfig())
    return rules.apply(df)
        





