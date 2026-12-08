# Project summary

A one-page overview of this repo. The README has the full details and how to run it.

## Question

Can a simple signal that compares SPY implied volatility with realised volatility pick times to sell or buy at-the-money straddles, after delta hedging and realistic trading costs?

## What I built

- A data pipeline that cleans a SPY option chain (2010 to 2023), maps vendor column names, and repairs corrupted option legs by put-call parity.
- A Black-Scholes pricer, Greeks, and an implied-vol solver (Newton's method with a bisection fallback).
- A signal built from a 30-day constant-maturity ATM IV minus 30-day realised vol, plus OTM skew, term slope and a vol-regime score.
- Trading rules (one-day execution lag, cooldown, 21-day maximum hold, optional short-only and contango gates), vega-target sizing, a band delta hedge, and a cost model (commissions, spread, slippage, fees).
- A daily event-driven backtest with stop-loss and profit-target exits on the full trade PnL, and forced exits before expiry.
- Greek PnL attribution, and a ledger check that NAV equals capital plus option, hedge and cost buckets on every day.
- Validation: in-sample parameter sweep, walk-forward out-of-sample test, block-bootstrap confidence intervals, a train/holdout split, and a breakdown by vol regime.
- 50 unit tests.

## Main results (2010 to 2023, band hedge)

| Item | Value |
|---|---|
| Trades | 20 |
| Total return | -0.12% |
| Sharpe | -0.02 (90% CI -0.33 to 0.32) |
| Theta | +$14,800 |
| Gamma | -$14,322 |
| Vega | +$2,880 |
| Costs | $7,614 |
| Attribution error | 8.2% |

- Theta and gamma almost cancel, so realised vol came in close to implied. The small edge left over is about the size of the trading costs.
- A variant tuned on 2010 to 2017 (short vol only, contango gate, lower threshold) raised the in-sample Sharpe from 0.20 to 0.27 but fell to -0.44 on the 2018 to 2023 holdout, against -0.17 for the default. It was not adopted.
- Walk-forward: mean in-sample Sharpe 0.21, mean out-of-sample -0.09.
- Conclusion: no proven edge on this sample.

## What I learned

- A ledger identity check and Greek attribution together are strong correctness tests. They exposed:
  - a double-charged spread;
  - stale exit prices;
  - off-ATM entries;
  - corrupted vendor Greeks behind six-figure fake vega PnL;
  - a dead term-structure input;
  - a skew input with the wrong sign.
- The earlier Sharpe of -11.6 was an artifact of subtracting a risk-free rate that was never credited. Sharpe has to be defined on excess returns.
- An unhedged short straddle can look profitable for reasons unrelated to volatility; the hedge is what makes it a vol trade.
- A holdout looked at once is the honest test. A tuned variant can look better in-sample and still be worse out-of-sample.

## Next steps

- Add more underlyings and a longer sample (20 trades in 14 years is too few).
- Test cheaper execution, since costs are about the size of the edge.
