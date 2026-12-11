# Derivatives pricing

Option pricing models, written while I was taking FINC306 (Derivatives) at the University of Otago. Future students are welcome to use them to check their understanding, but please follow your course's academic integrity rules.

![Binomial convergence](binomial_convergence.png)

## Contents

| File | What it does |
|---|---|
| [`black_scholes.py`](black_scholes.py) | Black-Scholes-Merton call and put prices with a continuous dividend yield, plus implied volatility by Newton-Raphson using vega |
| [`binomial_pricing.py`](binomial_pricing.py) | European and American calls and puts on a recombining binomial tree. Supports Cox-Ross-Rubinstein, Jarrow-Rudd and forward-tree parameterisations, can print the full tree of node values, and plots convergence as steps increase |
| [`jump_diffusion.py`](jump_diffusion.py) | Simulates price paths under geometric Brownian motion and a Merton-style jump diffusion (Poisson jumps), then compares their final-price distributions, tails and kurtosis. Drift and volatility are calibrated to the stock's history |
| [`vol_surface.py`](vol_surface.py) | Builds a 3D implied volatility surface (strike × time to maturity) from live option chains, filtered for liquidity |
| [`forward_from_parity.py`](forward_from_parity.py) | Backs out implied forward prices from call and put mid-quotes using put-call parity (`python forward_from_parity.py data.xlsx`) |

## Validation

The chart above checks the models against each other. With S=41, K=40, T=1, r=8%, q=3% and σ=30%:

- Black-Scholes call: **6.1451**; 1,000-step CRR tree: **6.1459**
- Put-call parity holds to machine precision (error around 1e-15)
- Implied volatility recovers the input σ=30% from the model price
- American put ≥ European put, as expected

## Usage

```python
from black_scholes import BlackScholes
from binomial_pricing import OptionPrice

BlackScholes(S=41, K=40, T=1, r=0.08, div=0.03, sigma=0.3).call_price()
OptionPrice(S=41, K=40, r=0.08, sigma=0.3, delta=0.03, tau=1, N=500, model="crr").ap()  # American put
```

Running `python binomial_pricing.py` or `python black_scholes.py` directly runs worked examples. These download the current 13-week T-bill rate, so they need an internet connection.
