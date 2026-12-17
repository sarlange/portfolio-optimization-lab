import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest
from src.efficient_frontier import generate_random_portfolios, simulate_efficient_frontier
from src.optimizer import optimize_portfolio, optimize_portfolio_details


def _synthetic_returns(n_days=252, n_assets=4, seed=123):
    rng = np.random.default_rng(seed)
    means = np.linspace(0.0003, 0.0009, n_assets)
    vols = np.linspace(0.01, 0.02, n_assets)
    data = rng.normal(loc=means, scale=vols, size=(n_days, n_assets))
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    cols = [f"ASSET_{i}" for i in range(n_assets)]
    return pd.DataFrame(data, index=dates, columns=cols)


def test_weight_constraints_long_only():
    df = _synthetic_returns()
    weights = optimize_portfolio(df.mean(), df.cov())
    assert np.isclose(np.sum(weights), 1.0)
    assert np.all((weights >= -1e-9) & (weights <= 1.0 + 1e-9))
    assert np.all((weights >= 0.0) | np.isclose(weights, 0.0))


def test_covariance_matrix_integrity():
    df = _synthetic_returns(n_assets=4)
    cov = df.cov().to_numpy()
    assert cov.shape == (4, 4)
    assert np.allclose(cov, cov.T)


def test_optimizer_convergence():
    df = _synthetic_returns()
    result = optimize_portfolio_details(df.mean(), df.cov())
    assert result.success is True
    assert np.isclose(np.sum(result.x), 1.0)


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        optimize_portfolio(np.array([]), np.empty((0, 0)))
    with pytest.raises(ValueError):
        optimize_portfolio(np.array([0.001]), np.array([[0.01]]))
    with pytest.raises(ValueError):
        optimize_portfolio(np.array([0.001, 0.002]), np.array([[0.01, 0.0], [0.005, 0.01]]))
    with pytest.raises(ValueError):
        optimize_portfolio(np.array([0.001, 0.002]), np.eye(3))


def test_efficient_frontier_outputs():
    df = _synthetic_returns()
    p1, w1 = generate_random_portfolios(df.mean(), df.cov(), num_portfolios=1000, seed=42)
    p2, w2 = generate_random_portfolios(df.mean(), df.cov(), num_portfolios=1000, seed=42)
    assert p1.shape == (1000, 3)
    assert np.allclose(w1, w2)
    assert np.allclose(w1.sum(axis=1), 1.0)
    ef = simulate_efficient_frontier(df.mean(), df.cov(), num_portfolios=1000, seed=42)
    for key in ("max_sharpe", "min_volatility", "equal_weight"):
        assert key in ef
        assert np.isclose(np.sum(ef[key]["weights"]), 1.0)
    assert ef["min_volatility"]["volatility"] <= ef["max_sharpe"]["volatility"] + 1e-6


def test_backtest_outputs():
    df = _synthetic_returns(n_days=300, n_assets=3, seed=99)
    train, test = df.iloc[:200], df.iloc[200:]
    bench = pd.Series(np.full(len(test), 0.0004), index=test.index)
    res = run_backtest(train, test, benchmark_returns=bench, benchmark_name="SPY")
    assert np.isclose(res["weights"].sum(), 1.0)
    assert list(res["cumulative_growth"].columns) == ["Max Sharpe", "Equal Weight (1/N)", "SPY"]
    assert set(res["metrics"].index) == {"Annualized Return", "Annualized Volatility", "Sharpe Ratio", "Max Drawdown"}
