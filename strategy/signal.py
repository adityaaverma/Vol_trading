"""
IV-vs-RV signal.

Each trading day is reduced to a handful of surface features, then combined
into one composite score `out`:

  iv            constant-maturity 30-day ATM implied vol (total-variance
                interpolation between the expiries either side of 30 DTE,
                the way VIX builds its 30-day point)
  rv            30-day close-to-close realised vol, from a complete daily
                spot series (one row per trading day)
  spread        iv - rv; its rolling z-score and percentile drive the score
  skew          OTM put IV minus OTM call IV, both ~3% OTM (about 25-delta
                at 30 DTE), within ONE expiry (the one nearest 30 DTE)
  term_slope    60-day ATM IV minus 30-day ATM IV (positive = contango)
  regime_score  -tanh(z(rv)/2): positive when realised vol is low vs its recent past
  liquidity     ATM bid-ask tightness. Used only as an entry GATE in
                strategy/rules.py; by default it does not push the score
                toward long or short vol (w_liquidity = 0).

Pass the full option chain (DTE 5-120) when you have it: that gives every
trading day a row and a real 60-day point for the term slope. The DTE 25-55
signal_data slice also works, with a shorter term-structure lever.
"""
import numpy as np
import pandas as pd

from vol.realized_vol import forward_realized_vol, realized_vol, log_returns

MIN_VALID_IV = 0.01      # vendor rows with IV ~0 / negative are errors, not quotes
MAX_VALID_IV = 3.0
NEAR_TARGET_DTE = 30
FAR_TARGET_DTE = 60
CM_NEAREST_TOL_DTE = 20  # without a bracketing pair, accept the nearest expiry within this
SKEW_MONEYNESS = 0.03    # |log(K/S)| for the OTM put / call legs
SKEW_TOL = 0.015         # reject skew legs further than this from the target moneyness

DEFAULT_SIGNAL_CONFIG = {
    "symbol": "SPY", "window": 30, "signal_mode": "short_rich_vol",
    "entry_z": 1.5, "exit_z": 0.50,
    "w_spread_z": 0.45, "w_spread_pctile": 0.15, "w_skew": 0.10,
    "w_term_slope": 0.10, "w_regime": 0.10, "w_liquidity": 0.0,
}


# ── Surface reduction: one row per trading day ────────────────────────────────

def _valid_iv(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return s.where((s > MIN_VALID_IV) & (s < MAX_VALID_IV))


def _interp_constant_maturity(dte: np.ndarray, iv: np.ndarray, target: float) -> float:
    """ATM IV at `target` DTE by linear interpolation in total variance (iv^2 * T)."""
    ok = np.isfinite(dte) & np.isfinite(iv)
    dte, iv = dte[ok], iv[ok]
    if dte.size == 0:
        return np.nan
    order = np.argsort(dte)
    dte, iv = dte[order], iv[order]
    below = np.flatnonzero(dte <= target)
    above = np.flatnonzero(dte >= target)
    if below.size and above.size:
        i, j = below[-1], above[0]
        if dte[i] == dte[j]:
            return float(iv[i])
        w = (target - dte[i]) / (dte[j] - dte[i])
        tv = (1 - w) * iv[i] ** 2 * dte[i] + w * iv[j] ** 2 * dte[j]
        return float(np.sqrt(max(tv, 0.0) / target))
    k = int(np.argmin(np.abs(dte - target)))
    return float(iv[k]) if abs(dte[k] - target) <= CM_NEAREST_TOL_DTE else np.nan


def build_daily_surface(data: pd.DataFrame) -> pd.DataFrame:
    """Reduce an option chain to one feature row per quote_date (see module docstring)."""
    df = data.copy()
    df["quote_date"] = pd.to_datetime(df["quote_date"])
    df["expire_date"] = pd.to_datetime(df["expire_date"])
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce").astype(float)
    df["dte"] = pd.to_numeric(df["dte"], errors="coerce")
    df["underlying_last"] = pd.to_numeric(df["underlying_last"], errors="coerce")

    # Calendar + spot: every quote_date in the input, one spot per day.
    spot = df.groupby("quote_date")["underlying_last"].median().sort_index()

    df = df[df["dte"].between(7, 120)]
    df = df[np.abs(np.log(df["strike"] / df["underlying_last"])) <= 0.12].copy()
    df["c_iv"] = _valid_iv(df["c_iv"])
    df["p_iv"] = _valid_iv(df["p_iv"])
    df["dist"] = (df["strike"] - df["underlying_last"]).abs()

    # ATM row per (date, expiry): strike nearest spot with at least one valid IV.
    d = df[df["c_iv"].notna() | df["p_iv"].notna()]
    atm = d.loc[d.groupby(["quote_date", "expire_date"])["dist"].idxmin()].copy()
    atm["atm_iv"] = atm[["c_iv", "p_iv"]].mean(axis=1)

    rows = []
    for date, g in atm.groupby("quote_date", sort=True):
        x, v = g["dte"].to_numpy(float), g["atm_iv"].to_numpy(float)
        rows.append((date,
                     _interp_constant_maturity(x, v, NEAR_TARGET_DTE),
                     _interp_constant_maturity(x, v, FAR_TARGET_DTE)))
    cm = pd.DataFrame(rows, columns=["quote_date", "iv", "iv_far"]).set_index("quote_date")

    # The expiry nearest 30 DTE: its ATM row feeds liquidity, its wings feed skew.
    near_idx = (atm["dte"] - NEAR_TARGET_DTE).abs().groupby(atm["quote_date"]).idxmin()
    near = atm.loc[near_idx].set_index("quote_date")

    wings = df.merge(near[["expire_date"]].reset_index(), on=["quote_date", "expire_date"])
    logm = np.log(wings["strike"] / wings["underlying_last"])
    put = wings[(logm < 0) & wings["p_iv"].notna()].assign(gap=(logm + SKEW_MONEYNESS).abs())
    call = wings[(logm > 0) & wings["c_iv"].notna()].assign(gap=(logm - SKEW_MONEYNESS).abs())
    put = put.loc[put.groupby("quote_date")["gap"].idxmin()]
    call = call.loc[call.groupby("quote_date")["gap"].idxmin()]
    put_iv = put.set_index("quote_date")["p_iv"].where(put.set_index("quote_date")["gap"] <= SKEW_TOL)
    call_iv = call.set_index("quote_date")["c_iv"].where(call.set_index("quote_date")["gap"] <= SKEW_TOL)

    keep = [c for c in ["expire_date", "strike", "dte", "c_iv", "p_iv", "c_bid", "c_ask", "p_bid", "p_ask",
                        "c_volume", "p_volume", "c_delta", "p_delta", "c_vega", "p_vega",
                        "c_theta", "p_theta", "c_gamma", "p_gamma"] if c in near.columns]
    out = pd.DataFrame(index=spot.index)
    out["underlying_last"] = spot
    out = out.join(cm).join(near[keep])
    out["iv"] = out["iv"].fillna(near["atm_iv"].reindex(out.index))   # no CM point: nearest-expiry ATM IV
    out["skew"] = put_iv.reindex(out.index) - call_iv.reindex(out.index)
    out["term_slope_raw"] = out["iv_far"] - out["iv"]
    out["call_put_iv_gap"] = out["c_iv"] - out["p_iv"]
    return out.rename_axis("quote_date").reset_index()


# ── Signal engine ─────────────────────────────────────────────────────────────

class volSignalEngine:
    def __init__(self, config):
        self.config = {**DEFAULT_SIGNAL_CONFIG, **(config or {})}
        self.window = self.config["window"]
        self.symbol = self.config["symbol"]
        self.entry_z = self.config["entry_z"]
        self.exit_z = self.config["exit_z"]
        self.signal_mode = self.config["signal_mode"]
        self.dailyData = pd.DataFrame()

    def compute_features(self, data: pd.DataFrame) -> pd.DataFrame:
        daily = build_daily_surface(data)
        # A missing IV for a day or two (no valid quotes) is carried forward;
        # longer holes stay NaN and produce no signal.
        daily["iv"] = daily["iv"].ffill(limit=3)

        spot = daily["underlying_last"].to_numpy(float)
        daily["returns"] = np.concatenate([[np.nan], log_returns(spot)])
        daily["rv"] = self._safe_realized_vol(spot)
        daily["fwd_rv"] = self._safe_forward_realized_vol(spot)   # research only — never used in `out`
        daily["spread"] = daily["iv"] - daily["rv"]
        daily["fwd_spread"] = daily["iv"] - daily["fwd_rv"]
        daily["spread_z"] = self._safe_z_score(daily["spread"].to_numpy(float))
        daily["spread_percentile"] = self._safe_percentile(daily["spread"].to_numpy(float))
        daily["iv_change_1d"] = daily["iv"].diff(1)
        daily["iv_change_5d"] = daily["iv"].diff(5)
        daily["rv_change_5d"] = daily["rv"].diff(5)
        daily["liquidity_score"] = self._compute_liquidity_score(daily)
        daily["term_slope"] = self._safe_z_score(daily["term_slope_raw"].to_numpy(float))
        daily["regime_score"] = self._compute_regime_score(daily["rv"])
        daily["skew_z"] = self._safe_z_score(daily["skew"].to_numpy(float))

        daily = daily.dropna(subset=["spread_z", "spread_percentile"]).reset_index(drop=True)

        contrib = self._compute_contributions(
            spread_z=daily["spread_z"].to_numpy(float),
            spread_pct=daily["spread_percentile"].to_numpy(float),
            skew_z=daily["skew_z"].to_numpy(float),
            term_slope=daily["term_slope"].to_numpy(float),
            regime=daily["regime_score"].to_numpy(float),
            liquidity=daily["liquidity_score"].to_numpy(float),
        )
        for column in contrib.columns:
            daily[column] = contrib[column].to_numpy()
        daily["out"] = contrib.sum(axis=1).to_numpy()

        signal_df = self._generate_signal(daily["out"].to_numpy())
        for column in signal_df.columns:
            daily[column] = signal_df[column].to_numpy()
        self.dailyData = daily
        return daily.copy()

    def _compute_liquidity_score(self, daily: pd.DataFrame) -> pd.Series:
        parts = []
        if "c_volume" in daily.columns and "p_volume" in daily.columns:
            volume = (pd.to_numeric(daily["c_volume"], errors="coerce").fillna(0)
                      + pd.to_numeric(daily["p_volume"], errors="coerce").fillna(0))
            parts.append(self._safe_z_score(np.log1p(volume).to_numpy(float)))

        if all(col in daily.columns for col in ["c_bid", "c_ask", "p_bid", "p_ask"]):
            c_spread = pd.to_numeric(daily["c_ask"], errors="coerce") - pd.to_numeric(daily["c_bid"], errors="coerce")
            p_spread = pd.to_numeric(daily["p_ask"], errors="coerce") - pd.to_numeric(daily["p_bid"], errors="coerce")
            spread = ((c_spread + p_spread) / 2).to_numpy(float)
            inv_spread = np.where(np.isfinite(spread) & (spread > 0), 1.0 / np.where(spread > 0, spread, 1.0), np.nan)
            parts.append(self._safe_z_score(inv_spread))

        if not parts:
            return pd.Series(np.full(len(daily), 0.5), index=daily.index, dtype=float)

        arr = np.vstack([np.asarray(p, dtype=float) for p in parts])
        valid_count = np.sum(np.isfinite(arr), axis=0)
        liquidity = np.divide(np.nansum(arr, axis=0), valid_count,
                              out=np.zeros(arr.shape[1], dtype=float), where=valid_count > 0)
        liquidity = 1.0 / (1.0 + np.exp(-np.clip(liquidity, -3, 3)))
        return pd.Series(np.where(valid_count > 0, liquidity, 0.5), index=daily.index)

    def _compute_regime_score(self, rv: pd.Series) -> pd.Series:
        rv_z = self._safe_z_score(pd.to_numeric(rv, errors="coerce").to_numpy(float))
        return pd.Series(-np.tanh(np.nan_to_num(rv_z, nan=0.0) / 2.0), index=rv.index)

    def _compute_contributions(self, spread_z, spread_pct, skew_z, term_slope, regime, liquidity) -> pd.DataFrame:
        c = self.config
        return pd.DataFrame({
            "spread_z_contrib":      c["w_spread_z"] * spread_z,
            "spread_pctile_contrib": c["w_spread_pctile"] * (spread_pct - 0.5),
            "skew_contrib":          c["w_skew"] * np.nan_to_num(skew_z, nan=0.0),
            "term_slope_contrib":    c["w_term_slope"] * np.nan_to_num(term_slope, nan=0.0),
            "regime_contrib":        c["w_regime"] * np.nan_to_num(regime, nan=0.0),
            "liquidity_contrib":     c["w_liquidity"] * np.nan_to_num(liquidity - 0.5, nan=0.0),
        })

    def _generate_signal(self, out: np.ndarray) -> pd.DataFrame:
        if len(out) == 0:
            return pd.DataFrame({"signal": pd.Series(dtype=int),
                                 "signal_side": pd.Series(dtype=object),
                                 "signal_change": pd.Series(dtype=int)})

        if self.signal_mode == "long_rich_vol":
            long_entry, short_entry = out >= self.entry_z, out <= -self.entry_z
            long_exit, short_exit = out <= self.exit_z, out >= -self.exit_z
        else:
            long_entry, short_entry = out <= -self.entry_z, out >= self.entry_z
            long_exit, short_exit = out >= -self.exit_z, out <= self.exit_z

        signal = np.zeros(len(out), dtype=int)
        position = 0
        for i in range(len(out)):
            if np.isfinite(out[i]):
                if position == 0:
                    if long_entry[i]:
                        position = 1
                    elif short_entry[i]:
                        position = -1
                elif position == 1 and long_exit[i]:
                    position = 0
                elif position == -1 and short_exit[i]:
                    position = 0
            signal[i] = position

        return pd.DataFrame({
            "signal": signal,
            "signal_side": np.where(signal > 0, "long_vol", np.where(signal < 0, "short_vol", "flat")),
            "signal_change": np.concatenate([[0], np.diff(signal)]),
        })

    def _safe_z_score(self, values: np.ndarray) -> np.ndarray:
        """
        Rolling z-score that tolerates gaps: a NaN only removes its own
        observation (np.convolve used to wipe out the whole 30-day window
        around it, which left term_slope 100% NaN).
        """
        s = pd.Series(np.asarray(values, dtype=float))
        min_obs = max(3, int(np.ceil(self.window * 0.6)))
        roll = s.rolling(self.window, min_periods=min_obs)
        sd = roll.std(ddof=0)
        z = (s - roll.mean()) / sd.where(sd > 1e-12)
        return z.to_numpy()

    def _safe_realized_vol(self, prices: np.ndarray) -> np.ndarray:
        arr = np.asarray(prices, dtype=float)
        if arr.size <= self.window:
            return np.full(arr.shape[0], np.nan, dtype=float)
        return realized_vol(arr, self.window)

    def _safe_forward_realized_vol(self, prices: np.ndarray) -> np.ndarray:
        arr = np.asarray(prices, dtype=float)
        if arr.size <= self.window:
            return np.full(arr.shape[0], np.nan, dtype=float)
        return forward_realized_vol(arr, self.window)

    def _safe_percentile(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        percentile = np.full(arr.shape[0], np.nan, dtype=float)
        for i in range(self.window - 1, len(arr)):
            window_data = arr[i - self.window + 1:i + 1]
            valid = np.isfinite(window_data)
            if not np.any(valid) or not np.isfinite(window_data[-1]):
                continue
            percentile[i] = np.mean(window_data[valid] <= window_data[-1])
        return percentile


def run_signal_pipeline(data: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Features + composite score + raw signal. `data` is an option chain (ideally the full chain)."""
    return volSignalEngine(config=config).compute_features(data)
