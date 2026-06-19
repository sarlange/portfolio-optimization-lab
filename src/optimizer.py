import numpy as np
from scipy.optimize import minimize


def portfolio_performance(
    weights,
    mean_returns,
    cov_matrix,
):
    annual_return = (
        np.sum(mean_returns * weights) * 252
    )

    annual_volatility = np.sqrt(
        np.dot(
            weights.T,
            np.dot(cov_matrix * 252, weights)
        )
    )

    return annual_return, annual_volatility


def negative_sharpe(
    weights,
    mean_returns,
    cov_matrix,
    risk_free_rate=0.03,
):
    returns, volatility = portfolio_performance(
        weights,
        mean_returns,
        cov_matrix,
    )

    sharpe = (
        returns - risk_free_rate
    ) / volatility

    return -sharpe


def optimize_portfolio(
    mean_returns,
    cov_matrix,
):
    num_assets = len(mean_returns)

    constraints = (
        {"type": "eq", "fun": lambda x: np.sum(x) - 1},
    )

    bounds = tuple(
        (0, 1)
        for asset in range(num_assets)
    )

    initial_weights = (
        np.ones(num_assets)
        / num_assets
    )

    result = minimize(
        negative_sharpe,
        initial_weights,
        args=(
            mean_returns,
            cov_matrix,
        ),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    return result.x
