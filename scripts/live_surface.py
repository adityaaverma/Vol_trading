"""
Live, smoothed 3D implied-vol surface for SPY (or any optionable ticker),
refreshed in place in a single window.

This replaces the previous Interactive-Brokers-based sketch, which required
a local TWS/Gateway connection and the `ibapi` package (not installed here,
not available in most dev environments) and had several bugs of its own
(typos referencing nonexistent attributes, an unpopulated DataFrame in the
plotting loop). This version needs only an internet connection — it pulls
the live chain from Yahoo Finance (data/loaders.py), the same fetch already
used by scripts/build_iv_surface.py.

Smoothing: vol/interpolation.py's build_iv_grid() fits a per-expiry
UnivariateSpline across the smile, then linearly interpolates across
expiries — a genuinely smoothed surface, not a raw scatter.

Live updates: a single matplotlib figure/axes is created once; each refresh
clears and redraws that same axes (matplotlib.animation.FuncAnimation) — no
new windows pop up. Close the window or Ctrl+C to stop.

Usage:
    python -m scripts.live_surface
    python -m scripts.live_surface --symbol SPY --refresh 45 --grid 60
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers the '3d' projection

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.loaders import load_option_chain_yahoo
from vol.iv_surface import compute_iv_for_chain
from vol.interpolation import build_iv_grid

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("LiveSurface")

RISK_FREE_RATE = 0.04
MIN_IV, MAX_IV = 0.01, 3.0  # sanity bounds — drop obviously-bad IV solves before smoothing


def fetch_surface(symbol: str, n_grid: int):
    """Fetch the live chain and return a smoothed (grid_k, grid_t, grid_iv, spot), or None."""
    df = load_option_chain_yahoo(symbol)
    if df.empty:
        logger.warning(f"No live contracts returned for {symbol}.")
        return None

    df_iv = compute_iv_for_chain(df, RISK_FREE_RATE)
    df_iv = df_iv.dropna(subset=["iv", "moneyness"])
    df_iv = df_iv[(df_iv["iv"] > MIN_IV) & (df_iv["iv"] < MAX_IV)]
    if df_iv.empty:
        logger.warning(f"No valid IV solves for {symbol} this refresh.")
        return None

    # build_iv_grid groups by 'expiry' and needs a 'time_to_expiry' column;
    # the Yahoo fetch already gives us 'T' (years to expiry) as both.
    df_iv = df_iv.copy()
    df_iv["expiry"] = df_iv["T"]
    df_iv["time_to_expiry"] = df_iv["T"]

    try:
        grid_k, grid_t, grid_iv = build_iv_grid(df_iv, n_strikes=n_grid, n_maturities=n_grid)
    except ValueError as e:
        logger.warning(f"Surface build failed this refresh: {e}")
        return None

    spot = float(df["spot"].iloc[0])
    return grid_k, grid_t, grid_iv, spot


def run(symbol: str, refresh_seconds: float, n_grid: int) -> None:
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    try:
        fig.canvas.manager.set_window_title(f"{symbol} Live IV Surface")
    except Exception:
        pass  # not all backends support a window title

    state = {"n_updates": 0, "colorbar": None}

    def update(_frame):
        result = fetch_surface(symbol, n_grid)
        if result is None:
            return []
        grid_k, grid_t, grid_iv, spot = result
        state["n_updates"] += 1

        ax.clear()
        surf = ax.plot_surface(
            grid_k, grid_t, grid_iv,
            cmap="viridis", edgecolor="none", antialiased=True, alpha=0.95,
        )
        ax.set_xlabel("Log-Moneyness  log(K/S)")
        ax.set_ylabel("Time to Expiry (years)")
        ax.set_zlabel("Implied Volatility")

        # Redraw the colorbar in place each refresh (removing the stale one)
        # rather than stacking a new one every frame.
        if state["colorbar"] is not None:
            state["colorbar"].remove()
        state["colorbar"] = fig.colorbar(surf, ax=ax, shrink=0.6, aspect=12, pad=0.1, label="IV")

        ts = pd.Timestamp.now().strftime("%H:%M:%S")
        ax.set_title(
            f"{symbol} Live IV Surface — spot ${spot:.2f} — "
            f"updated {ts}  (refresh #{state['n_updates']})",
            fontsize=11, fontweight="bold",
        )
        return [surf]

    ani = animation.FuncAnimation(
        fig, update, interval=refresh_seconds * 1000, cache_frame_data=False,
    )
    print(f"Live {symbol} IV surface — refreshing every {refresh_seconds:.0f}s. "
          f"Close the window or Ctrl+C to stop.")
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        # Keep a reference so it isn't garbage-collected mid-animation.
        run._ani = ani


def main() -> None:
    p = argparse.ArgumentParser(description="Live, smoothed 3D implied-vol surface.")
    p.add_argument("--symbol", default="SPY", help="Underlying ticker (default: SPY)")
    p.add_argument("--refresh", type=float, default=45.0,
                    help="Seconds between refreshes (default: 45)")
    p.add_argument("--grid", type=int, default=60,
                    help="Surface grid resolution per axis (default: 60)")
    args = p.parse_args()

    run(args.symbol, args.refresh, args.grid)


if __name__ == "__main__":
    main()
