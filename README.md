# Vol_trading: SPY volatility backtest

A backtest of one idea: options on SPY are sometimes priced for more movement than SPY actually delivers, and sometimes for less. If you can tell which, you can sell or buy that movement.

This repo tests that idea on historical SPY option data from 2010 to 2023. It trades at-the-money straddles, hedges away the direction risk, and then checks where every dollar of profit or loss came from.

It is a research project, not a live trading system. Nothing here connects to a broker.

## The idea in plain words

Two numbers drive everything.

**Implied volatility (IV)** is how much movement the option market is pricing in. You back it out of option prices.

**Realised volatility (RV)** is how much SPY actually moved. You compute it from daily returns.

A straddle is a call and a put at the same strike. If you sell one, you collect premium every day (theta), but you lose money whenever SPY moves a lot (gamma). If you hedge the direction away by trading SPY shares, what is left is a bet on IV versus RV.

For a delta-hedged position, the profit per day is roughly:

$$
\text{PnL} \approx \frac{1}{2} \, \Gamma \, S^2 \left( \sigma_R^2 - \sigma_I^2 \right) dt
$$

- $\Gamma$ is the option's gamma and $S$ is the SPY price.
- $\sigma_R$ is realised vol and $\sigma_I$ is implied vol.
- For a short straddle the sign flips: you make money when SPY moves less than the market expected.

The strategy sells straddles when IV looks expensive relative to RV and buys them when IV looks cheap.

## How it works

The code runs as a pipeline. Each step lives in its own folder.

1. **Data** (`data/`). Loads the raw SPY option chain, fixes column names from different vendors, and repairs corrupted rows. Where one leg of a strike has impossible Greeks (negative vega, zero IV), it is rebuilt from the other leg by put-call parity. The result is a full chain (DTE 5 to 120) used for both the signal and pricing positions.
2. **Signal** (`strategy/signal.py`). Each trading day is reduced to a few numbers:
   - a 30-day constant-maturity ATM implied vol, interpolated in total variance between the expiries either side of 30 days, the way VIX builds its 30-day point;
   - 30-day realised vol from the daily SPY close;
   - skew: the IV of a put about 3% out of the money minus a call about 3% out of the money, in the same expiry;
   - term slope: 60-day ATM IV minus 30-day ATM IV;
   - a vol-regime score.

   The gap between IV and RV is turned into a rolling z-score and combined with the other inputs into one score, using hand-set weights.
3. **Rules** (`strategy/rules.py`). Turns the score into trades. It waits one day before acting (so the backtest never trades on information it would not have had), skips illiquid days, enforces a cooldown between trades, and closes anything held longer than 21 days. Optional gates can restrict trading to short vol only, or block short vol while the term structure is inverted.
4. **Sizing** (`strategy/sizing.py`). Sizes each straddle to a fixed dollar vega, so every trade carries a similar amount of vol risk.
5. **Hedging and costs** (`execution/`). Buys or sells SPY shares to stay close to delta-neutral. By default it only re-hedges when the drift passes 30 shares. Option fills are booked at the mid price, and the half bid-ask spread, commissions, slippage and regulatory fees are charged as costs.
6. **Backtest** (`backtest/engine.py`). Steps through every trading day: open, mark to market, hedge, and close. The entry picks the expiry first (DTE closest to 40, inside 25 to 55), then the delta-neutral strike in that expiry. A trade closes on the exit signal, a 40% stop-loss or 50% profit target, the 21-day limit, or 7 days before expiry. The stop and target are measured on the whole trade (option + hedge − costs), not the option leg alone. Anything still open on the last day is closed and pays exit costs.
7. **Attribution** (`strategy/position.py`). Splits each day's option PnL into delta, gamma, vega and theta using a Taylor expansion. If these pieces do not add up to the real PnL, something in the data or the code is wrong.

All the default settings live in one place: `config.py`. The run also checks the ledger on every day: NAV must equal capital + option PnL + hedge PnL − costs.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put the raw option chain at `data/SPY_ALL_YEARS_MASTER.parquet`, or point `RAW_DATA_PATH` in `config.py` at your own file. Column names are mapped automatically in `data/data_pipeline.py`.

## Running it

```bash
python -m scripts.run_backtest
```

The first run builds and caches the cleaned data in `data/processed/`. Later runs load the cache.

You get a summary in the terminal (returns, Sharpe, the Greek breakdown, the ledger check, bootstrap confidence intervals and a breakdown by vol regime), a chart at `logs/backtest_results.png`, and an interactive report at `logs/tearsheet.html`.

The main settings can be changed from the command line:

```bash
python -m scripts.run_backtest --entry-z 1.75 --hedge-threshold 15 --min-liquidity 0.0
python -m scripts.run_backtest --start 2018-01-01 --end 2023-12-29     # one period only
python -m scripts.run_backtest --short-only --contango-gate            # optional gates
python -m scripts.run_backtest --hedge-mode DAILY --tag daily          # writes logs/*_daily.*
python -m scripts.run_backtest --help
```

### Other scripts

| Script | What it does |
|---|---|
| `scripts.optimize_params` | Tries 108 parameter combinations and ranks them by Sharpe. This is in-sample, so treat it as a sensitivity check, not a result. |
| `scripts.walk_forward` | The honest version of the above. Picks the best settings on past data only, then tests them on the next unseen period, five times. |
| `scripts.live_signal` | Pulls today's SPY chain from Yahoo Finance and runs it through the same signal code. A wiring demo, not a tradeable signal. |
| `scripts.live_surface` | Draws a live 3D implied-vol surface from Yahoo Finance data and refreshes it on a timer. |

Unit tests are in `tests/` (50 tests) and run with `pytest`.

## Results

Full run on SPY options, 2010 to 2023, default settings (band hedging):

| Metric | Value |
|---|---|
| Trades | 20 |
| Win rate | 60.0% |
| Total return | -0.12% (-$1,215 on $1M) |
| Sharpe ratio | -0.02 (90% CI -0.33 to 0.32) |
| Max drawdown | -1.44% |
| Option PnL | +$34,202 |
| Hedge PnL | -$27,803 |
| Costs | $7,614 |
| Greek attribution error | 8.2% |

**The short version: after costs the strategy breaks even, and there is no edge you can tell apart from noise.**

![Band-hedge backtest results](logs/backtest_results_band.png)

### Where the money came from

| Source | PnL |
|---|---|
| Theta (premium collected) | +$14,800 |
| Gamma (losses from SPY moving) | -$14,322 |
| Vega (IV changes) | +$2,880 |
| Delta | +$28,049 |
| Greeks total | +$31,407 |
| Actual option PnL | +$34,202 |

Theta and gamma almost cancel. That means realised vol ended up close to what the market had priced in. The delta PnL is offset by the hedge, which is the hedge doing its job. What is left (about $3k of vega plus a few thousand from the hedge not being perfect) is roughly what the trading costs take.

The four Greeks explain the option PnL to within 8.2%. The rest comes from cross-effects the model leaves out (vanna and charm) and from days where a missing IV is carried forward.

### Hedged vs unhedged

| Hedge mode | Return | Sharpe | Win rate |
|---|---|---|---|
| Band (default) | -0.12% | -0.02 | 60.0% |
| Daily | -0.15% | -0.02 | 60.0% |
| None | +2.17% | 0.21 | 75.0% |

The unhedged version looks best, but that is misleading. Without a hedge the position is a bet on SPY's direction, and the profit came from how SPY happened to move over this period. It says nothing about whether the vol signal works.

### A note on the Sharpe ratio

Sharpe is computed on daily NAV returns with no risk-free rate subtracted. The $1M of capital is collateral; in a real account it would sit in T-bills and earn the risk-free rate, so the NAV returns here are already returns in excess of cash. An earlier version subtracted 5% a year without ever crediting interest, which produced a Sharpe of -11.6 whatever the strategy did. Sharpe does not change with position size, so it cannot be improved by trading bigger.

### Trying to improve it (and why it was not adopted)

To avoid fitting to noise, 2010 to 2017 was used to choose changes and 2018 to 2023 was kept untouched as a holdout and looked at once.

On 2010 to 2017 the best variant with at least 30 trades was: short vol only, no short vol while the term structure is inverted, and a lower entry threshold (0.75). It raised the in-sample Sharpe from 0.20 to 0.27.

| Period | Default Sharpe | Tuned Sharpe |
|---|---|---|
| 2010-2017 (used to choose) | 0.20 (11 trades) | 0.27 (52 trades) |
| 2018-2023 (holdout) | -0.17 (9 trades) | -0.44 (40 trades) |

The tuned version did worse on the holdout, and even before costs it lost money there. So it was not adopted. The two gates remain available as `--short-only` and `--contango-gate`.

### Vol regime

| Regime at entry | Trades | Win rate | PnL |
|---|---|---|---|
| Realised vol rising vs its recent past | 7 | 57.1% | +$921 |
| Middle | 6 | 50.0% | -$2,214 |
| Realised vol falling vs its recent past | 7 | 71.4% | +$78 |

With 6 or 7 trades per bucket, these differences are not meaningful.

### Does it hold up?

- **Walk-forward test.** In each of five folds the best settings are picked on past data only and tested on the next two years. The mean in-sample Sharpe was 0.21 and the mean out-of-sample Sharpe was -0.09, on 0 to 5 trades per test period.
- **Bootstrap (5,000 resamples).** The 90% confidence interval for total PnL is -$19,205 to +$15,245, and 47.9% of resamples made money. The Sharpe interval (block bootstrap, 10-day blocks) is -0.33 to 0.32.

So the fair conclusion is "no proven edge on this sample", not "this strategy loses money". The signal trades rarely (20 trades in 14 years), so more underlyings or a longer sample would be the next thing to try.

## Bugs found and fixed

The Greek attribution and a ledger check are what exposed these.

**Data**
- **Corrupted option legs.** About 260,000 rows had one leg with impossible values (negative vega down to -2,210, zero or negative IV, zero gamma at the money). Clipping kept them (-2,210 became -50, about 100 times a real vega), which produced six-figure fake vega PnL. Bad legs are now rebuilt from the other leg by put-call parity.
- **Fake vega spike at entry.** If no valid IV existed on the entry day, the position started with an IV of 0. Entry IV now starts as missing instead.

**Accounting**
- **Spread charged twice.** Options were filled at the bid or ask and the half-spread was also charged as a cost, which hid about $6.6k of loss outside every PnL bucket. Fills are now at mid with the spread charged once, and NAV reconciles to within a cent on every day.
- **Stale exit prices.** A position held into its last week could leave the data (DTE below 5) and be closed at an old quote. One trade booked about $3.1k of profit that did not exist. Positions now close 7 days before expiry, and an expired contract settles at intrinsic value.
- **Wrong contract at entry.** The strike was chosen across all expiries before the expiry was chosen, so 12 of 29 trades were off the money and some fell back to 7-day weeklies. The expiry is now chosen first.
- **Stop-loss on the wrong number.** Stops and targets looked only at the option leg, which moves with SPY's direction even when the book is hedged. They now use the trade's full PnL.
- **Other ledger fixes.** Trade PnL now includes entry costs. A hedge that flips from long to short shares realises the old position. Theta is no longer counted twice on the entry day. Days with a missing quote no longer produce Greek PnL from stale Greeks. Positions still open at the end are closed.

**Signal**
- **Dead term-structure input.** The term slope was NaN on every day (a rolling z-score turned one missing value into a 30-day gap), so it never affected the score.
- **Skew with the wrong sign.** It compared in-the-money options from different expiries and was negative on about 80% of days. It now uses out-of-the-money options from one expiry.
- **Missing trading days.** About 25 days with no option in the 25 to 55 DTE band had no signal row. On those days positions were not marked or hedged, and multi-day moves were treated as one-day returns in realised vol. The signal now covers every trading day.
- **Liquidity pushing direction.** The liquidity score added to the short-vol side of the score. It is now only a gate.

**Metrics and validation**
- **Sharpe** (see above), **Sortino** (now uses downside deviation over all days), and zero-trade runs (Sharpe is now undefined instead of 0, so they no longer win the parameter search).
- **Walk-forward** picked the setting that lost the most, because of the Sharpe problem, and could start a test period inside a trade entered before it. Both are fixed.
- **Rules** could switch from long to short in one step without the engine noticing, so the engine kept the old side. An opposite signal is now an exit.

## Limitations

- Backtest only. No live trading.
- The Greek breakdown is a second-order approximation, so it will never match exactly.
- The vendor data is noisy and needed repairs. Treat it with care.
- The signal weights are set by hand, not fitted.
- One underlying, 14 years, 20 trades. Too small a sample to prove or disprove an edge.

## Repo layout

```
backtest/        backtest engine, portfolio ledger, performance metrics,
                 bootstrap confidence intervals, vol-regime breakdown
bs/              Black-Scholes pricing, Greeks, implied-vol solver
                 (Newton's method, with bisection as a fallback)
config.py        all default settings in one place
data/            loading, column mapping, cleaning, caching
execution/       delta hedging and transaction costs
strategy/        signal, trading rules, sizing, straddle positions
visualization/   static and interactive charts
scripts/         entry point and research scripts
tests/           unit tests
```
