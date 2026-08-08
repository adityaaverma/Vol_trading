"""
Live data integration demo: fetches today's real SPY option chain via
yfinance, reshapes it to the pipeline's schema, and runs it through the
actual strategy/signal.py machinery (the same code path scripts/run_backtest.py
uses) — appended onto the cached historical signal_data for rolling-window
context (the composite signal needs a trailing window of prior days to
compute z-scores; a single day's snapshot alone can't provide that).

IMPORTANT CAVEAT: the cached historical dataset ends 2023-12-29. Whatever
today's date is, there is a real gap between that cache and "now" — so the
rolling-window statistics (realized vol, IV z-score) are computed against a
stale historical backdrop, not a true trailing-30-trading-day window. This
script demonstrates that live data can be wired into the same pipeline the
backtest uses (real fetch, real schema, real signal code) — it is NOT a
temporally valid live trading signal. It also inherits the caveat already
documented in README.md: walk-forward validation on this dataset found no
robust out-of-sample edge for this signal in the first place. Not investment
advice.

Usage:
    python -m scripts.live_signal
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import pytz
import yfinance as yf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.data_pipeline import load_signal_data
from strategy.signal import run_signal_pipeline
from config import SIGNAL_DATA_PATH

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("LiveSignal")

DTE_MIN, DTE_MAX = 20, 60
MAX_EXPIRIES = 4
LOOKBACK_DAYS = 400  # trailing slice of the CACHED history spliced in for rolling-window context


def fetch_live_chain(symbol: str = "SPY") -> pd.DataFrame:
    """Fetch today's option chain and reshape it to match signal_data's schema
    (one row per strike+expiry, calls and puts side by side)."""
    ny_tz = pytz.timezone("America/New_York")
    today = pd.Timestamp(pd.Timestamp.now(tz=ny_tz).date())

    ticker = yf.Ticker(symbol)
    spot = float(ticker.fast_info["last_price"])

    rows = []
    used_expiries = 0
    for expiry_str in ticker.options:
        expiry = pd.Timestamp(expiry_str)
        dte = (expiry - today).days
        if dte < DTE_MIN:
            continue
        if dte > DTE_MAX:
            break
        if used_expiries >= MAX_EXPIRIES:
            break
        used_expiries += 1

        chain = ticker.option_chain(expiry_str)
        calls = chain.calls.set_index("strike")
        puts = chain.puts.set_index("strike")
        strikes = sorted(set(calls.index) & set(puts.index))

        for strike in strikes:
            c, p = calls.loc[strike], puts.loc[strike]
            if c["bid"] <= 0 or c["ask"] <= 0 or p["bid"] <= 0 or p["ask"] <= 0:
                continue
            rows.append({
                "quote_date": today, "expire_date": expiry, "strike": float(strike),
                "dte": dte, "underlying_last": spot,
                "c_bid": float(c["bid"]), "c_ask": float(c["ask"]), "c_iv": float(c["impliedVolatility"]),
                "p_bid": float(p["bid"]), "p_ask": float(p["ask"]), "p_iv": float(p["impliedVolatility"]),
            })

    return pd.DataFrame(rows)


def main() -> None:
    logger.info("Fetching live SPY option chain via yfinance...")
    try:
        live_day = fetch_live_chain()
    except Exception as e:
        print(f"Live fetch failed ({e}). yfinance option-chain data can be flaky/rate-limited;")
        print("this is a research demo, not a production data feed.")
        return

    if live_day.empty:
        print("No usable live contracts found (DTE window or bid/ask filter dropped everything).")
        return

    logger.info(f"Fetched {len(live_day)} live contracts across "
                f"{live_day['expire_date'].nunique()} expiries.")

    logger.info("Loading cached historical signal_data for rolling-window context...")
    history = load_signal_data(SIGNAL_DATA_PATH)
    history = history[history["quote_date"] >= history["quote_date"].max() - pd.Timedelta(days=LOOKBACK_DAYS)]
    history_end = history["quote_date"].max()

    combined = pd.concat([history, live_day], ignore_index=True)
    result = run_signal_pipeline(combined)

    today_ts = live_day["quote_date"].iloc[0]
    today_row = result[result["quote_date"] == today_ts]
    if today_row.empty:
        print("Live day was dropped during signal computation (likely missing rolling-window history).")
        return

    r = today_row.iloc[-1]
    signal_label = {1: "LONG VOL (buy straddle)", -1: "SHORT VOL (sell straddle)", 0: "FLAT (no trade)"}

    print("\n" + "=" * 66)
    print(f"  LIVE SIGNAL READ — {today_ts.date()}  (SPY spot ${r['underlying_last']:.2f})")
    print("=" * 66)
    print(f"  ATM IV              : {r['iv']*100:.1f}%")
    print(f"  Realized Vol (30d)  : {r['rv']*100:.1f}%")
    print(f"  IV - RV Spread      : {r['spread']*100:+.1f} vol pts")
    print(f"  Spread Z-score      : {r['spread_z']:+.2f}")
    print(f"  Composite score     : {r['out']:+.2f}")
    print(f"  Signal              : {signal_label.get(int(r['signal']), 'UNKNOWN')}")
    print("=" * 66)
    gap_days = (today_ts - history_end).days
    print(f"NOTE: rolling-window context comes from cached history ending "
          f"{history_end.date()} ({gap_days:,} days before today) — this demonstrates the live")
    print("data plumbing working end-to-end, not a temporally valid trading signal.")
    print("This repo's own walk-forward validation (scripts/walk_forward.py) found no robust")
    print("out-of-sample edge for this signal. Not investment advice.\n")


if __name__ == "__main__":
    main()
