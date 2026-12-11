# Monte Carlo DCF engine

A discounted cash flow (DCF) model that treats its key assumptions as probability distributions. It runs thousands of simulations and reports the resulting distribution of implied share prices, rather than a single point estimate.

![Sample output](Sample_output.png)

## Method

For each simulation run:

1. **Draw assumptions.**
   - Revenue growth for each forecast year: normal distribution
   - EBIT margin: triangular distribution (low / mode / high)
   - Capex as a % of revenue: uniform distribution
   - WACC and terminal growth: normal distributions, with optional clamps
2. **Project free cash flow** over the forecast horizon (default 5 years):
   `FCF = EBIT − tax + depreciation − capex`, with depreciation and capex as a share of revenue.
3. **Terminal value** using the Gordon growth model: `TV = FCF_N × (1 + g) / (WACC − g)`. Draws where WACC is not at least 0.5 percentage points above terminal growth are skipped, because the formula is undefined or explodes there. The script reports how many draws were skipped.
4. **Equity value per share** = (PV of FCFs + PV of terminal value − net debt) / shares outstanding.

The output gives the median and the 10th–90th percentile range of implied share prices, plus a histogram.

**Data:** base revenue, total debt, cash and shares outstanding come from Yahoo Finance via `yfinance`. Every other input comes from the YAML config.

## Usage

```bash
cp default_yaml.yaml my_stock.yaml   # edit the ticker and assumptions
python monte_carlo_generic.py my_stock.yaml
```

## Config reference

| Key | Used for |
|---|---|
| `ticker` | Yahoo Finance ticker |
| `model.horizon_years` | Forecast length in years |
| `model.simulation_runs` | Number of Monte Carlo draws |
| `model.revenue.growth.mean` / `sd` | Annual revenue growth (normal) |
| `model.ebit_margin.low` / `mode` / `high` | EBIT margin (triangular) |
| `model.tax_rate.value` | Effective tax rate |
| `model.depreciation.value` | Depreciation as % of revenue |
| `model.capex.low` / `high` | Capex as % of revenue (uniform) |
| `model.wacc.mean` / `sd` / `clamp` | Discount rate |
| `model.terminal_growth.mean` / `sd` / `clamp` | Terminal growth rate |

The template also includes keys for alternative distributions, data overrides and net debt treatment. These are **not yet implemented**; the engine currently ignores them.

## Sample configs

[`sample_configs/`](sample_configs/) holds the inputs for 22 past runs. Each file records its as-of date, and some note where their assumptions came from (company filings, Capital IQ, comparable-company margins). They are kept as examples of how to set up the inputs, not as recommendations.

## Limitations

- No working capital line in free cash flow.
- Each draw is independent, so growth, margins and the discount rate are not correlated with each other.
- Revenue, debt, cash and share count are taken from Yahoo Finance at run time, so results change with the data and the run date.
