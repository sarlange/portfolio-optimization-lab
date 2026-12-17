import numpy as np
from scipy.optimize import minimize

TRADING_DAYS = 252


def _validate_inputs(mean_returns, cov_matrix):
    mean_arr = np.asarray(mean_returns, dtype=float)
    cov_arr = np.asarray(cov_matrix, dtype=float)
    if mean_arr.ndim != 1 or mean_arr.size == 0:
        raise ValueError("mean_returns must be a non-empty 1D array.")
    if mean_arr.size < 2:
        raise ValueError("At least two assets are required for portfolio optimization.")
    if not np.all(np.isfinite(mean_arr)):
        raise ValueError("mean_returns must contain only finite values.")
    n_assets = mean_arr.size
    if cov_arr.ndim != 2 or cov_arr.shape != (n_assets, n_assets):
        raise ValueError(f"cov_matrix must have shape ({n_assets}, {n_assets}), got {cov_arr.shape}.")
    if not np.all(np.isfinite(cov_arr)):
        raise ValueError("cov_matrix must contain only finite values.")
    if not np.allclose(cov_arr, cov_arr.T, atol=1e-8):
        raise ValueError("cov_matrix must be symmetric.")
    return mean_arr, cov_arr


def portfolio_performance(weights, mean_returns, cov_matrix):
    w = np.asarray(weights, dtype=float)
    m = np.asarray(mean_returns, dtype=float)
    c = np.asarray(cov_matrix, dtype=float)
    returns = float(np.sum(m * w) * TRADING_DAYS)
    variance = float(np.dot(w.T, np.dot(c * TRADING_DAYS, w)))
    volatility = float(np.sqrt(max(variance, 0.0)))
    return returns, volatility


def negative_sharpe(weights, mean_returns, cov_matrix, risk_free_rate=0.03):
    p_ret, p_vol = portfolio_performance(weights, mean_returns, cov_matrix)
    if p_vol == 0:
        return 0.0
    return -(p_ret - risk_free_rate) / p_vol


def portfolio_volatility(weights, mean_returns, cov_matrix):
    return portfolio_performance(weights, mean_returns, cov_matrix)[1]


def optimize_portfolio_details(mean_returns, cov_matrix, risk_free_rate=0.03):
    mean_arr, cov_arr = _validate_inputs(mean_returns, cov_matrix)
    n = len(mean_arr)
    constraints = {"type": "eq", "fun": lambda x: np.sum(x) - 1.0}
    bounds = tuple((0.0, 1.0) for _ in range(n))
    init_guess = np.full(n, 1.0 / n)
    result = minimize(negative_sharpe, init_guess, args=(mean_arr, cov_arr, risk_free_rate), method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        raise ValueError(f"Optimization failed to converge: {result.message}")
    return result


def optimize_portfolio(mean_returns, cov_matrix, risk_free_rate=0.03):
    return optimize_portfolio_details(mean_returns, cov_matrix, risk_free_rate=risk_free_rate).x


def optimize_min_volatility(mean_returns, cov_matrix):
    mean_arr, cov_arr = _validate_inputs(mean_returns, cov_matrix)
    n = len(mean_arr)
    constraints = {"type": "eq", "fun": lambda x: np.sum(x) - 1.0}
    bounds = tuple((0.0, 1.0) for _ in range(n))
    init_guess = np.full(n, 1.0 / n)
    result = minimize(portfolio_volatility, init_guess, args=(mean_arr, cov_arr), method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        raise ValueError(f"Minimum volatility optimization failed: {result.message}")
    return result.x
