from datetime import date
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.backtest import run_backtest
from src.data_loader import calculate_returns, load_prices
from src.efficient_frontier import simulate_efficient_frontier
from src.optimizer import optimize_portfolio, portfolio_performance

st.set_page_config(page_title="Portfolio Optimization Lab", layout="wide")
st.title("Portfolio Optimization Lab")

st.sidebar.header("Portfolio Settings")
tickers_input = st.sidebar.text_input("Tickers (comma-separated)", "AAPL,MSFT,GOOGL,AMZN")
start_date = st.sidebar.date_input("Start Date", value=date(2020, 1, 1))
risk_free_rate = st.sidebar.number_input("Risk-Free Rate", min_value=0.0, max_value=0.2, value=0.03, step=0.005)

tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

if len(tickers) < 2:
    st.warning("Please enter at least two valid ticker symbols.")
    st.stop()

prices = load_prices(tickers, start=str(start_date))
returns = calculate_returns(prices)
mean_returns = returns.mean()
cov_matrix = returns.cov()

tab_opt, tab_ef, tab_bt = st.tabs(["Optimizer", "Efficient Frontier", "Backtest"])

with tab_opt:
    st.subheader("Max-Sharpe Portfolio")
    weights = optimize_portfolio(mean_returns, cov_matrix, risk_free_rate=risk_free_rate)
    exp_ret, vol = portfolio_performance(weights, mean_returns, cov_matrix)
    sharpe = (exp_ret - risk_free_rate) / vol if vol > 0 else 0.0
    col1, col2, col3 = st.columns(3)
    col1.metric("Expected Annual Return", f"{exp_ret:.2%}")
    col2.metric("Annual Volatility", f"{vol:.2%}")
    col3.metric("Sharpe Ratio", f"{sharpe:.2f}")
    weights_df = pd.DataFrame({"Ticker": returns.columns, "Weight": weights})
    st.dataframe(weights_df.style.format({"Weight": "{:.2%}"}), use_container_width=True)

with tab_ef:
    st.subheader("Efficient Frontier")
    n_sims = st.slider("Simulated Portfolios", min_value=1000, max_value=5000, value=3000, step=500)
    ef = simulate_efficient_frontier(mean_returns, cov_matrix, num_portfolios=n_sims, risk_free_rate=risk_free_rate)
    pts = ef["portfolios"]
    fig, ax = plt.subplots(figsize=(9, 5))
    sc = ax.scatter(pts["Volatility"], pts["Return"], c=pts["Sharpe"], cmap="viridis", alpha=0.45, s=15)
    fig.colorbar(sc, ax=ax, label="Sharpe Ratio")
    ms, mv, eq = ef["max_sharpe"], ef["min_volatility"], ef["equal_weight"]
    ax.scatter(ms["volatility"], ms["return"], marker="*", color="red", s=240, label="Max Sharpe")
    ax.scatter(mv["volatility"], mv["return"], marker="D", color="blue", s=120, label="Min Volatility")
    ax.scatter(eq["volatility"], eq["return"], marker="s", color="orange", s=120, label="Equal Weight (1/N)")
    ax.set_xlabel("Annualized Volatility")
    ax.set_ylabel("Annualized Expected Return")
    ax.set_title("Monte Carlo Efficient Frontier")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    summary_df = pd.DataFrame([
        {"Portfolio": "Max Sharpe", "Return": ms["return"], "Volatility": ms["volatility"], "Sharpe": ms["sharpe"]},
        {"Portfolio": "Min Volatility", "Return": mv["return"], "Volatility": mv["volatility"], "Sharpe": mv["sharpe"]},
        {"Portfolio": "Equal Weight (1/N)", "Return": eq["return"], "Volatility": eq["volatility"], "Sharpe": eq["sharpe"]},
    ])
    st.dataframe(summary_df.style.format({"Return": "{:.2%}", "Volatility": "{:.2%}", "Sharpe": "{:.2f}"}), use_container_width=True)

with tab_bt:
    st.subheader("Out-of-Sample Backtest")
    c1, c2, c3, c4 = st.columns(4)
    train_start = c1.date_input("Train Start", value=date(2020, 1, 1))
    train_end = c2.date_input("Train End", value=date(2024, 12, 31))
    test_start = c3.date_input("Test Start", value=date(2025, 1, 1))
    test_end = c4.date_input("Test End", value=date.today())
    bench_ticker = st.text_input("Benchmark Ticker (optional)", "SPY").strip().upper()
    bt_prices = load_prices(tickers, start=str(train_start), end=str(test_end))
    bt_returns = calculate_returns(bt_prices)
    train_ret = bt_returns.loc[str(train_start):str(train_end)]
    test_ret = bt_returns.loc[str(test_start):str(test_end)]
    if train_ret.empty or test_ret.empty:
        st.warning("Insufficient data for the selected train/test windows.")
    else:
        bench_ret = None
        if bench_ticker:
            bp = load_prices(bench_ticker, start=str(test_start), end=str(test_end))
            bench_ret = calculate_returns(bp)
        res = run_backtest(train_ret, test_ret, benchmark_returns=bench_ret, benchmark_name=bench_ticker or "Benchmark", risk_free_rate=risk_free_rate)
        st.markdown("#### Cumulative Growth of $1 (Out-of-Sample)")
        st.line_chart(res["cumulative_growth"])
        st.markdown("#### Performance Comparison")
        st.dataframe(res["metrics"].style.format("{:.4f}"), use_container_width=True)
        st.markdown("#### Frozen In-Sample Max-Sharpe Weights")
        st.dataframe(res["weights"].to_frame("Weight").style.format({"Weight": "{:.2%}"}), use_container_width=True)
