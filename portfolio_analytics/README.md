# Portfolio analytics

Measures of co-movement and risk-adjusted return for groups of assets.

## Contents

| File | What it does |
|---|---|
| [`correlation_matrix.py`](correlation_matrix.py) | Correlation heatmaps of daily log returns, average correlation of each asset with the rest, and annualised Sharpe ratios. Includes example watchlists by sector and asset class (ETFs, shipping, aerospace, Korean equities, NZX-listed funds) |
| [`sharpe_ratios.py`](sharpe_ratios.py) | Annualised Sharpe ratios ranked across a list of tickers, plus correlation heatmaps and hierarchically clustered correlation maps (`seaborn.clustermap`) |
| [`find_beta.py`](find_beta.py) | Beta of a stock against SPY, calculated as cov(r_stock, r_market) / var(r_market) from daily log returns. Run `python find_beta.py TICKER` |

## Conventions

- Returns are daily log returns.
- Annualisation uses about 252 trading days.
- The risk-free rate defaults to 4%. You can set it in each function.
