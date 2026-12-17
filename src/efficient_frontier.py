import numpy as np
import pandas as pd
from src.optimizer import (
    _validate_inputs,
    optimize_min_volatility,
    optimize_portfolio,
    portfolio_performance,
)


def _summarize_portfolio(weights, mean_returns, cov_matrix, risk_free_rate=0.03):
    ret, vol = portfolio_performance(weights, mean_returns, cov_matrix)
    sharpe = (ret - risk_free_rate) / vol if vol > 0 else 0.0
    return {
        "weights": np.asarray(weights, dtype=float),
        "return": float(ret),
        "volatility": float(vol),
        "sharpe": float(sharpe),
    }


def generate_random_portfolios(mean_returns, cov_matrix, num_portfolios=3000, risk_free_rate=0.03, seed=42):
    mean_arr, cov_arr = _validate_inputs(mean_returns, cov_matrix)
    if int(num_portfolios) < 1:
        raise ValueError("num_portfolios must be at least 1.")
    n_assets = len(mean_arr)
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(n_assets), size=int(num_portfolios))
    records = []
    for w in weights:
        ret, vol = portfolio_performance(w, mean_arr, cov_arr)
        sharpe = (ret - risk_free_rate) / vol if vol > 0 else 0.0
        records.append({"Return": ret, "Volatility": vol, "Sharpe": sharpe})
    return pd.DataFrame(records), weights


def simulate_efficient_frontier(mean_returns, cov_matrix, num_portfolios=3000, risk_free_rate=0.03, seed=42):
    mean_arr, cov_arr = _validate_inputs(mean_returns, cov_matrix)
    portfolios_df, weights = generate_random_portfolios(mean_arr, cov_arr, num_portfolios=num_portfolios, risk_free_rate=risk_free_rate, seed=seed)
    max_sharpe_w = optimize_portfolio(mean_arr, cov_arr, risk_free_rate=risk_free_rate)
    min_vol_w = optimize_min_volatility(mean_arr, cov_arr)
    eq_w = np.full(len(mean_arr), 1.0 / len(mean_arr))
    return {
        "portfolios": portfolios_df,
        "weights": weights,
        "max_sharpe": _summarize_portfolio(max_sharpe_w, mean_arr, cov_arr, risk_free_rate),
        "min_volatility": _summarize_portfolio(min_vol_w, mean_arr, cov_arr, risk_free_rate),
        "equal_weight": _summarize_portfolio(eq_w, mean_arr, cov_arr, risk_free_rate),
    }
