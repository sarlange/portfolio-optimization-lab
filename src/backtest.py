import numpy as np
import pandas as pd
from src.optimizer import TRADING_DAYS, optimize_portfolio


def compute_max_drawdown(cumulative_growth):
    if len(cumulative_growth) == 0:
        raise ValueError("cumulative_growth must not be empty.")
    running_max = cumulative_growth.cummax()
    drawdown = cumulative_growth / running_max - 1.0
    return float(drawdown.min())


def compute_performance_metrics(daily_returns, risk_free_rate=0.03, trading_days=TRADING_DAYS):
    series = pd.Series(daily_returns).dropna()
    if series.empty:
        raise ValueError("daily_returns must not be empty.")
    cumulative = (1.0 + series).cumprod()
    ann_return = float(cumulative.iloc[-1] ** (trading_days / len(series)) - 1.0)
    ann_vol = float(series.std(ddof=1) * np.sqrt(trading_days)) if len(series) > 1 else 0.0
    sharpe = float((ann_return - risk_free_rate) / ann_vol) if ann_vol > 0 else 0.0
    max_dd = compute_max_drawdown(cumulative)
    return {
        "Annualized Return": ann_return,
        "Annualized Volatility": ann_vol,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": max_dd,
    }


def run_backtest(train_returns, test_returns, benchmark_returns=None, benchmark_name="SPY", risk_free_rate=0.03):
    if not isinstance(train_returns, pd.DataFrame) or not isinstance(test_returns, pd.DataFrame):
        raise ValueError("train_returns and test_returns must be pandas DataFrames.")
    if train_returns.empty or test_returns.empty:
        raise ValueError("train_returns and test_returns must not be empty.")
    if train_returns.shape[1] < 2:
        raise ValueError("At least two assets are required for backtesting.")
    if list(train_returns.columns) != list(test_returns.columns):
        test_returns = test_returns[train_returns.columns]
    mean_returns = train_returns.mean()
    cov_matrix = train_returns.cov()
    opt_weights = optimize_portfolio(mean_returns, cov_matrix, risk_free_rate=risk_free_rate)
    eq_weights = np.full(train_returns.shape[1], 1.0 / train_returns.shape[1])
    opt_daily = pd.Series(test_returns.to_numpy() @ opt_weights, index=test_returns.index)
    eq_daily = pd.Series(test_returns.to_numpy() @ eq_weights, index=test_returns.index)
    cum_dict = {"Max Sharpe": (1.0 + opt_daily).cumprod(), "Equal Weight (1/N)": (1.0 + eq_daily).cumprod()}
    metrics_dict = {"Max Sharpe": compute_performance_metrics(opt_daily, risk_free_rate), "Equal Weight (1/N)": compute_performance_metrics(eq_daily, risk_free_rate)}
    if benchmark_returns is not None:
        bench = benchmark_returns.iloc[:, 0] if isinstance(benchmark_returns, pd.DataFrame) else pd.Series(benchmark_returns)
        bench = bench.reindex(test_returns.index).dropna()
        if not bench.empty:
            cum_dict[benchmark_name] = (1.0 + bench).cumprod()
            metrics_dict[benchmark_name] = compute_performance_metrics(bench, risk_free_rate)
    return {"weights": pd.Series(opt_weights, index=train_returns.columns), "cumulative_growth": pd.DataFrame(cum_dict), "metrics": pd.DataFrame(metrics_dict)}
