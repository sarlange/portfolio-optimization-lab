# Portfolio Optimization Lab

A quantitative finance project focused on portfolio construction and optimization.

## Features

- Historical market data download
- Daily return calculations
- Mean-Variance Optimization
- Maximum Sharpe Ratio Portfolio
- Portfolio Allocation Visualization

## Technologies

- Python
- NumPy
- Pandas
- SciPy
- Yahoo Finance API
- Streamlit

## Example Portfolio

| Ticker | Weight |
|----------|----------|
| AAPL | 25% |
| MSFT | 30% |
| NVDA | 35% |
| GOOGL | 10% |

## Future Improvements

- Risk Parity
- Black-Litterman Model

## Limitations & Why Max-Sharpe Isn't Always Optimal

- **Historical returns do not predict future returns:** Sample means and covariances reflect past regimes and can shift out-of-sample.
- **Sensitivity to mean-return estimation error:** Small errors in expected return estimates can cause large swings in optimal weights.
- **Portfolio concentration and overfitting:** Unconstrained long-only Max-Sharpe portfolios often concentrate heavily in a few historical winners.
- **Sensitivity to the assumed risk-free rate:** Changing the risk-free rate alters the tangency portfolio and resulting allocations.

## Testing

Run the deterministic unit test suite (using synthetic return matrices with no live network calls):

```bash
pytest -v
```

Verified invariants:
- Long-only weight constraints (`sum(weights) == 1.0` and `0.0 <= w <= 1.0`)
- Covariance matrix integrity (`(N, N)` shape and symmetry)
- Optimizer convergence (`success=True`)
- `ValueError` raised on invalid, empty, non-symmetric, or single-asset inputs
- Reproducible Efficient Frontier simulation and out-of-sample Backtest outputs
