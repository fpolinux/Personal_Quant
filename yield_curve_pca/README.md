# Yield curve PCA

Principal component analysis of the US Treasury yield curve, written with minimal libraries so that each step of the maths is visible.

**Data:** the Federal Reserve's [Gürkaynak, Sack and Wright nominal yield curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm) (`feds200628.csv`). It gives zero-coupon yields at maturities of 1–30 years, daily, from 1985 to October 2026 (10,214 trading days with full data).

![Yield curves](Yield_Curves.png)

## Method

1. Centre the yields at each maturity. They aren't scaled by standard deviation, since all maturities are in the same units.
2. Build the 30 × 30 covariance matrix.
3. Find its eigenvalues and eigenvectors (`numpy.linalg.eigh`).
4. Rank the components by eigenvalue and keep the top three.
5. Project the centred yields onto them to get the time series of each component.

## Results

| Component | Usual interpretation | Variance explained |
|---|---|---|
| PC1 | Level (parallel shift) | 97.4% |
| PC2 | Slope (steepening or flattening) | 2.5% |
| PC3 | Curvature (twist) | 0.1% |

So three factors explain almost all of the movement in a 30-point curve.

![Explained variance](PC_Explained_Variance.png)

## Usage

```bash
python pca.py
```

The script is laid out in `# %%` cells, so you can also step through it interactively in VS Code or Jupyter. It plots yield curves for chosen dates (including September 2008 and March 2020), the trajectory of each component, and the explained variance.
