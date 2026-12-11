# Personal Quant

A collection of quantitative finance projects in Python: equity valuation, derivatives pricing, fixed income, risk and return modelling, and simple systematic strategies. I started most of these during my finance studies at the University of Otago and kept building on them.

## Projects

| Project | What it does | Key methods |
|---|---|---|
| [DCF engine](dcf_engine/) | Values a company as a distribution of share prices, not a single number | Discounted cash flow, Monte Carlo simulation, YAML-driven assumptions |
| [Derivatives pricing](derivatives_pricing/) | Prices European and American options and builds an implied volatility surface | Black-Scholes, binomial trees (CRR, Jarrow-Rudd, forward), Newton-Raphson IV, jump diffusion |
| [Yield curve PCA](yield_curve_pca/) | Breaks 40 years of US Treasury yield curves into level, slope and curvature | Principal component analysis implemented from the covariance matrix |
| [Market risk](market_risk/) | Models the shape of daily returns and how volatility changes over time | Distribution fitting with Q-Q diagnostics, GARCH(1,1), tail-event analysis |
| [Portfolio analytics](portfolio_analytics/) | Measures how assets move together and their risk-adjusted returns | Correlation matrices and clustering, Sharpe ratios, beta |
| [Trading strategies](trading_strategies/) | Backtests and explores simple systematic ideas | Moving-average trend following, pairs regression, volume analysis |

## Highlights

**Binomial trees converging to Black-Scholes**, as the number of steps grows, for three tree types ([derivatives pricing](derivatives_pricing/)):

![Binomial convergence](derivatives_pricing/binomial_convergence.png)

**Explained variance of yield curve principal components** from 1985 to 2026 ([yield curve PCA](yield_curve_pca/)):

![PCA explained variance](yield_curve_pca/PC_Explained_Variance.png)

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Each project folder has its own README with what it does, how to run it and example output. Most scripts download market data from Yahoo Finance through [`yfinance`](https://github.com/ranaroussi/yfinance), so they need an internet connection.

## Notes

- This is a personal learning portfolio. Nothing here is investment advice.
- Market data from Yahoo Finance is for personal and educational use.
- If you spot a mistake, please open an issue.
