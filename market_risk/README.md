# Market risk

Tools for looking at how returns are distributed and how volatility changes over time.

## Contents

| File | What it does |
|---|---|
| [`return_distributions.py`](return_distributions.py) | Fits normal, lognormal, gamma and Student-t distributions to daily absolute log returns. It compares the fits with KDE overlays, Q-Q plots and Q-Q residual panels, and reports the RMSE of each fit |
| [`volatility_garch.py`](volatility_garch.py) | Estimates a GARCH(1,1) model and compares its conditional volatility with 21-day rolling historical volatility. Prints the model summary and a 5-day volatility forecast, both daily and annualised |
| [`tail_returns.py`](tail_returns.py) | Plots every day on which a ticker's log return was beyond a threshold (for example, all days SPY fell more than 5%), to show how tail events cluster in time |

## Usage

Set the ticker at the bottom of each script (or in its `__main__` block), then run it:

```bash
python return_distributions.py
python volatility_garch.py
python tail_returns.py
```

All three download daily prices from Yahoo Finance.
