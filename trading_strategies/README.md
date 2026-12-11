# Trading strategies

Small experiments with systematic trading ideas. They are for learning, not for live trading.

## Contents

| File | What it does |
|---|---|
| [`momentum.py`](momentum.py) | Long-only trend following on SPY: hold when the price is above its moving average (24-day simple MA by default, or optionally an exponential MA), otherwise sit in cash. The signal is lagged one day to avoid look-ahead bias. Compares cumulative returns and annualised Sharpe ratios with buy-and-hold, and reports the time spent invested and the number of signal changes |
| [`pairs_testing.py`](pairs_testing.py) | OLS regression of one asset's returns on another's (statsmodels), as a first check for pairs. The example uses the same company listed on the ASX and the NZX |
| [`volume_tracing.py`](volume_tracing.py) | Compares trading volume with price: log volume against log returns, and 20-day volume moving averages against the closing price |

## Limitations of the backtest

- No transaction costs, slippage or taxes.
- Cash earns nothing while the strategy is out of the market.
- Parameters were chosen on the same period they are tested on, so the results are in-sample.
