# Vol_tarding

An event-driven backtesting research framework for a SPY volatility mean-reversion
strategy: trades ATM straddles based on IV-vs-realized-vol dislocations, delta-hedges
the resulting exposure, and attributes PnL back to Greeks (delta/gamma/vega/theta) to
sanity-check that the risk model actually explains the P&L.

This is a research/backtest engine, not a live trading system — there's no broker
integration in the main pipeline.

## Strategy

The core thesis is volatility mean-reversion: when implied vol is rich relative to
realized vol, sell straddles (harvest theta, hedge away the resulting delta with the
underlying); when IV is cheap relative to RV, buy straddles instead. Position sizing
targets a fixed dollar vega exposure, and open positions are delta-hedged daily within
a configurable no-trade band to control hedging costs.

## Architecture

```
data/                → ingest & clean raw SPY option chain (parquet), resolve vendor
                        column aliases, clip corrupted Greek outliers, split into
                        full_chain (backtest lookups) and signal_data (ATM signal
                        features)
       ↓
strategy/signal.py   → IV-vs-RV spread, skew, term structure, liquidity → composite
                        signal score
       ↓
strategy/rules.py    → liquidity gate, execution lag, cooldown, max-holding-days →
                        executable entry/exit flags
       ↓
strategy/sizing.py   → vega-target / vol-target / Kelly position sizing
       ↓
strategy/position.py → straddle construction, strike selection, per-bar
                        mark-to-market + Taylor-expansion Greek attribution
       ↓
execution/           → delta-hedge engine (execution/delta_hedge.py) and transaction
                        cost model (execution/transactions_costs.py) — commissions,
                        spread, slippage, SEC/TAF fees
       ↓
backtest/engine.py   → daily event loop: entry → mark-to-market → hedge → exit,
                        with stop-loss / profit-take risk guards
       ↓
backtest/performance.py → Sharpe/Sortino/Calmar, drawdown, trade stats
```

Entry point: `scripts/run_backtest.py`. All strategy parameters (rules, sizing,
hedging, costs, backtest) are centralized in `config.py`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place the raw option-chain parquet at `data/SPY_ALL_YEARS_MASTER.parquet` (or point
`RAW_DATA_PATH` in `config.py` at your own vendor file — column names are normalized
via the alias map in `data/data_pipeline.py`).

## Run

```bash
python -m scripts.run_backtest
```

First run builds and caches `data/processed/full_chain.parquet` and
`signal_data.parquet`; subsequent runs load the cache. Output:
- Console tear sheet (returns, Sharpe/Sortino, Greek-attribution reconciliation,
  bootstrap confidence intervals, regime-conditional breakdown)
- `logs/backtest_results.png` — static performance dashboard
- `logs/tearsheet.html` — interactive tear sheet (NAV/drawdown, PnL buckets, Greek
  attribution — open it in a browser)

Key parameters are exposed as CLI flags instead of requiring a code edit:

```bash
python -m scripts.run_backtest --entry-z 1.75 --hedge-threshold 15 --min-liquidity 0.0
python -m scripts.run_backtest --help   # full flag list
```

### Research tools

```bash
python -m scripts.optimize_params
```
Grid-searches entry/exit z-score thresholds, hedge band width, position sizing,
and the liquidity gate (108 backtests, ~2 min) and ranks by Sharpe. Full grid
saved to `logs/param_sweep.csv`. **This is an in-sample sweep** — every config is
scored on the same historical window it's chosen from, so treat the ranking as a
sensitivity diagnostic, not a validated result (see Sample results below).

```bash
python -m scripts.walk_forward
```
Expanding-window out-of-sample validation: 5 folds, each picks the best config
using only its training window, then scores that fixed config on the following
unseen window. Directly tests whether `optimize_params.py`'s in-sample picks
transfer. Results saved to `logs/walk_forward_results.csv`.

```bash
python -m scripts.live_signal
```
Fetches today's real SPY option chain via yfinance and runs it through the same
signal pipeline as the backtest, spliced onto the cached historical data for
rolling-window context — demonstrates the live-data wiring end-to-end (see the
script's own docstring for why the resulting number isn't a temporally valid
signal given the gap between the cached dataset and "today").

```bash
python -m scripts.live_surface
python -m scripts.live_surface --symbol SPY --refresh 45 --grid 60
```
Live, smoothed 3D implied-vol surface — pulls the live chain from Yahoo Finance,
fits a per-expiry spline smile and interpolates across expiries
(`vol/interpolation.py::build_iv_grid`), and redraws the same matplotlib window
in place on a timer (`matplotlib.animation.FuncAnimation` — no new windows pop
up per refresh). Close the window or Ctrl+C to stop.

## Sample results

From a full-history run after the fixes below (SPY, 2018–2023 chain):

| Metric | Value |
|---|---|
| Total Return | -0.93% |
| Sharpe Ratio | -11.56 |
| Max Drawdown | -2.14% |
| Total Option PnL | $36,909 |
| Total Hedge PnL | -$30,317 |
| Num Trades | 29 |
| Win Rate | 55.2% |
| Greek-attribution residual | 3.1% |

The strategy's raw returns are not the point of this repo — it's a research
prototype, not a tuned production strategy. The metric worth noting is the
**Greek-attribution residual**: how well `delta_pnl + gamma_pnl + vega_pnl + theta_pnl`
(the Taylor-expansion PnL explanation) reconciles with the actual option PnL. Before
the fixes below this residual was ~190% — meaning the risk attribution was
unreliable — it now reconciles to ~3%, which is in line with the expected error of a
second-order Taylor approximation.

### Why the returns are negative

Running `scripts/optimize_params.py` (108 configs across signal sensitivity, hedge
band, sizing, and liquidity gate) surfaces a clear, honest pattern rather than a bug:

- The **default config has the best gross edge in the entire grid**
  (Option PnL + Hedge PnL = +$6,592) — the signal isn't random. But $9,262 of
  transaction costs (commissions, spreads, hedge slippage) exceed that edge, so
  the net return is slightly negative.
- Raising the entry threshold (fewer, higher-conviction trades) cuts costs
  dramatically and even flips a few configs net-positive (e.g. `entry_z=1.75` →
  +0.45% return on $1,204 of costs) — but drops to only 4 trades over 6 years of
  history, too few for the Sharpe ratio to mean anything statistically.
- No config in the swept grid, in either signal direction (`short_rich_vol` /
  `long_rich_vol`), produced both a trustworthy trade count (≥10) **and** a
  positive Sharpe on this dataset.

In short: there's a real but thin edge that current transaction costs mostly
consume, and the sample (one SPY chain, ~6 years, a straddle-only signal) is too
small to distinguish a genuinely tunable edge from noise. Widening the edge
(better entry timing, cheaper execution, or a richer feature set) or extending the
dataset are the natural next steps — not something a parameter tweak alone fixes.

### Confirming it: walk-forward validation and bootstrap CIs

Two follow-up checks, both run on the full 2010–2023 chain (not the 6-year slice
above):

- **`scripts/walk_forward.py`** (5 expanding-window folds, in-sample config
  selection → out-of-sample test): every fold's winning in-sample config performed
  *worse* out-of-sample (mean OOS Sharpe -7.89 vs. mean IS Sharpe -6.44). That's
  the textbook overfitting signature — `optimize_params.py`'s in-sample "best"
  config is fit to noise, not a transferable edge.
- **`backtest.bootstrap`** (5,000-resample bootstrap on the default-config run):
  the *trade-level* PnL confidence interval is wide and straddles zero
  (point estimate -$2,638, 90% CI [-$28,887, +$22,507] — 45.5% of resamples were
  net profitable), so the negative total PnL isn't statistically distinguishable
  from noise at the trade level. The *daily-return* Sharpe CI, by contrast, is
  robustly negative ([-14.51, -9.70], 0% of resamples positive) — the smooth
  day-to-day cost/hedge drag is a more reliable signal than the lumpy per-trade
  PnL. Together: don't trust either the OOS-losing config or the point-estimate
  Sharpe alone — the honest read is "no demonstrated edge," not "definitely a
  loser," on this sample size.

## What was fixed

The vendor option chain contained a handful of correctness issues that silently
corrupted the PnL attribution:

- **Corrupted Greek data** — ~2% of vendor `vega` rows and a few `gamma` rows
  contained sentinel/garbage values (e.g. a put vega of -2,210, a gamma of
  -1,526,895 — impossible for a SPY option). Now clipped to sane bounds at
  ingestion (`data/data_pipeline.py`).
- **Phantom vega spike at entry** — when neither leg had a valid IV at entry, the
  position seeded `entry_iv = 0.0` instead of `NaN`. The first bar real IV appeared,
  the engine attributed a full-magnitude vega swing (`new_iv - 0.0`) with no matching
  price move (`strategy/position.py`).
- **Double-counted entry-day theta** — the first mark-to-market call after entry
  floored `days_elapsed` to 1 instead of 0, decaying a full day of theta on the entry
  bar itself (`strategy/position.py`).
- **Stale Greeks on synthetic fallback bars** — on the rare data-gap exit path, the
  fallback row zeroed that bar's Greeks but attribution still multiplied the *prior*
  bar's real Greeks against the real spot move, fabricating delta/gamma PnL with no
  matching price change (`backtest/engine.py`).

## Known limitations

- Research/backtest only — no broker integration in the main pipeline.
- Greek-based PnL attribution is a first/second-order Taylor approximation
  (`delta·dS + ½·gamma·dS² + theta·dt + vega·dσ`); it will never perfectly reconcile
  with actual mark-to-market PnL (cross terms like vanna/charm aren't modeled).
- Vendor Greek data required outlier clipping (see above) — treat the underlying
  chain data as noisy, not ground truth.
- `scripts/build_iv_surface.py` and `scripts/live_surface.py` are standalone
  IV-surface utilities (live Yahoo Finance data), not part of the main backtest
  pipeline.
- The strategy's edge is thin and mostly consumed by transaction costs on this
  dataset (see "Why the returns are negative" above) — this is a strategy-research
  finding, not a data/code defect.

## Repo layout

```
backtest/       event-driven engine, portfolio ledger, performance metrics,
                 bootstrap confidence intervals (bootstrap.py), regime
                 breakdown (regime.py)
bs/             Black-Scholes pricing, Greeks, implied-vol solver
config.py       single source of truth for strategy configuration
data/           ingestion, column normalization, Greek sanity clipping, caching
execution/      delta-hedge engine, transaction cost model
strategy/       signal generation, trade rules, position sizing, straddle positions
visualization/  static (matplotlib) and interactive (Plotly) reporting
tests/          pytest unit tests
scripts/        entry points and research tools:
                   run_backtest.py    — main entry point (CLI flags, see Run)
                   optimize_params.py — in-sample parameter grid search
                   walk_forward.py    — out-of-sample walk-forward validation
                   live_signal.py     — live yfinance data → signal pipeline demo
                   build_iv_surface.py / live_surface.py — standalone IV-surface
                     utilities, not part of the main backtest pipeline
```
