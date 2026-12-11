## Estimate a stock's beta against the S&P 500 (SPY) from daily log returns.
## beta = cov(r_stock, r_market) / var(r_market)
import sys
import numpy as np
import yfinance as yf

def log_returns(tickers, start, end):
    prices = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    return np.log(prices / prices.shift(1)).dropna()

def beta(stock, market="SPY", start="2024-10-08", end="2025-10-08"):
    r = log_returns([stock, market], start, end)
    cov = np.cov(r[stock], r[market])
    return cov[0, 1] / cov[1, 1]

if __name__ == "__main__":
    stock = sys.argv[1] if len(sys.argv) > 1 else "ARDT"
    print(f"Beta of {stock} vs SPY: {beta(stock.upper()):.3f}")
