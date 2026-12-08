"""
Interactive HTML tearsheet for a completed backtest run.

Builds one self-contained HTML file (Plotly, no external CDN dependency at
render time since figures embed their own JS) with:
  - NAV / equity curve, shaded drawdown, entry/exit markers
  - PnL bucket breakdown (option / hedge / costs)
  - Greek PnL attribution (delta / gamma / vega / theta)
  - A metrics summary table

This mirrors the matplotlib dashboard in scripts/run_backtest.py:plot_results,
but as a single interactive artifact a reviewer can open in a browser and
hover/zoom instead of a static PNG.
"""

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

_DARK_BG = "#111318"
_PANEL_BG = "#1a1d24"
_GRID = "rgba(255,255,255,0.08)"


def _entry_exit_markers(results_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Derive entry/exit points from has_position transitions in results_df."""
    if "has_position" not in results_df.columns:
        empty = results_df.iloc[0:0]
        return empty, empty

    has_pos = results_df["has_position"].astype(bool)
    prev = has_pos.shift(1).fillna(False)

    entries = results_df[has_pos & ~prev]
    exits = results_df[~has_pos & prev]
    return entries, exits


def build_tearsheet_html(
    results_df: pd.DataFrame,
    metrics: dict,
    out_path: str = "logs/tearsheet.html",
) -> Optional[str]:
    """Render an interactive HTML tearsheet and save it to out_path."""
    if results_df.empty:
        logger.warning("build_tearsheet_html: empty results_df, nothing to render.")
        return None

    dates = results_df["date"]
    entries, exits = _entry_exit_markers(results_df)

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.5, 0.25, 0.25],
        subplot_titles=(
            "Portfolio NAV & Drawdown",
            "PnL Bucket Attribution",
            "Greek PnL Attribution (Taylor Expansion)",
        ),
    )

    # ── Row 1: NAV + drawdown ────────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=dates, y=results_df["nav"], mode="lines", name="NAV",
            line=dict(color="#00FFCC", width=2),
        ),
        row=1, col=1,
    )
    if "drawdown" in results_df.columns:
        fig.add_trace(
            go.Scatter(
                # shade between NAV and its running peak: the area is the drawdown
                x=dates, y=results_df["nav"].cummax(),
                mode="lines", name="Running peak", line=dict(color="#FF3366", width=0),
                fill="tonexty", fillcolor="rgba(255,51,102,0.12)", showlegend=False,
            ),
            row=1, col=1,
        )
    if not entries.empty:
        fig.add_trace(
            go.Scatter(
                x=entries["date"], y=entries["nav"], mode="markers", name="Entry",
                marker=dict(color="#7FFF00", size=8, symbol="triangle-up"),
            ),
            row=1, col=1,
        )
    if not exits.empty:
        fig.add_trace(
            go.Scatter(
                x=exits["date"], y=exits["nav"], mode="markers", name="Exit",
                marker=dict(color="#FF8C00", size=8, symbol="triangle-down"),
            ),
            row=1, col=1,
        )

    # ── Row 2: PnL buckets ───────────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(x=dates, y=results_df["cumulative_option_pnl"], mode="lines",
                    name="Option PnL", line=dict(color="#FF3366", width=1.5)),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=dates, y=results_df["cumulative_hedge_pnl"], mode="lines",
                    name="Hedge PnL", line=dict(color="#33CCFF", width=1.5)),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(x=dates, y=-results_df["cumulative_costs"], mode="lines",
                    name="Frictions (-Costs)", line=dict(color="#FFCC00", width=1.5)),
        row=2, col=1,
    )

    # ── Row 3: Greek attribution ─────────────────────────────────────────────
    greek_cols = {
        "cumulative_delta_pnl": ("#FF8C00", "Delta PnL"),
        "cumulative_gamma_pnl": ("#7FFF00", "Gamma PnL"),
        "cumulative_vega_pnl":  ("#DA70D6", "Vega PnL"),
        "cumulative_theta_pnl": ("#87CEEB", "Theta PnL"),
    }
    for col, (color, label) in greek_cols.items():
        if col in results_df.columns:
            fig.add_trace(
                go.Scatter(x=dates, y=results_df[col], mode="lines", name=label,
                            line=dict(color=color, width=1.5)),
                row=3, col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=_DARK_BG,
        plot_bgcolor=_PANEL_BG,
        title="Volatility Strategy — Interactive Tear Sheet",
        height=1000,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=90, b=40, l=60, r=30),
    )
    fig.update_xaxes(gridcolor=_GRID)
    fig.update_yaxes(gridcolor=_GRID, zerolinecolor=_GRID)
    fig.update_yaxes(title_text="NAV ($)", row=1, col=1)
    fig.update_yaxes(title_text="Cumulative PnL ($)", row=2, col=1)
    fig.update_yaxes(title_text="Cumulative PnL ($)", row=3, col=1)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    metrics_html = _metrics_table_html(metrics)
    # Inline the full Plotly library so the file is self-contained and opens
    # correctly offline (no CDN dependency).
    fig_html = fig.to_html(include_plotlyjs=True, full_html=False)

    with open(out_path, "w") as f:
        f.write(f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Volatility Strategy Tear Sheet</title>
<style>
  body {{ background:{_DARK_BG}; color:#e8e8ea; font-family: -apple-system, Helvetica, Arial, sans-serif; margin:0; padding:24px; }}
  h1 {{ font-size:20px; font-weight:600; margin:0 0 16px; }}
  table {{ border-collapse:collapse; margin-bottom:24px; }}
  td {{ padding:6px 18px 6px 0; font-size:14px; }}
  td.label {{ color:#9a9aa5; }}
  td.value {{ font-variant-numeric: tabular-nums; font-weight:600; }}
</style>
</head>
<body>
<h1>Volatility Strategy — Tear Sheet</h1>
{metrics_html}
{fig_html}
</body>
</html>""")

    logger.info(f"Saved interactive tear sheet to {out_path}")
    return out_path


def _metrics_table_html(metrics: dict) -> str:
    rows = [
        ("Total Return",     f"{metrics.get('total_return_pct', 0):.2f}%"),
        ("CAGR",              f"{metrics.get('cagr_pct', 0):.2f}%"),
        ("Sharpe Ratio",      f"{metrics.get('sharpe', 0):.2f}"),
        ("Sortino Ratio",     f"{metrics.get('sortino', 0):.2f}"),
        ("Max Drawdown",      f"{metrics.get('max_drawdown_pct', 0):.2f}%"),
        ("Total Option PnL",  f"${metrics.get('total_option_pnl', 0):,.0f}"),
        ("Total Hedge PnL",   f"${metrics.get('total_hedge_pnl', 0):,.0f}"),
        ("Total Frictions",   f"${metrics.get('total_costs', 0):,.0f}"),
        ("Num Trades",        f"{metrics.get('num_trades', 0):.0f}"),
        ("Win Rate",          f"{metrics.get('win_rate_pct', 0):.1f}%"),
    ]
    cells = "".join(
        f'<tr><td class="label">{label}</td><td class="value">{value}</td></tr>'
        for label, value in rows
    )
    return f"<table>{cells}</table>"
