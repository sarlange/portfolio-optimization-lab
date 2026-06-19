import streamlit as st
import pandas as pd

from src.data_loader import (
    load_prices,
    calculate_returns,
)

from src.optimizer import (
    optimize_portfolio,
)

st.title(
    "Portfolio Optimization Lab"
)

tickers = st.text_input(
    "Tickers",
    "AAPL,MSFT,GOOGL,NVDA"
)

if st.button("Optimize"):

    ticker_list = [
        x.strip()
        for x in tickers.split(",")
    ]

    prices = load_prices(
        ticker_list
    )

    returns = calculate_returns(
        prices
    )

    weights = optimize_portfolio(
        returns.mean(),
        returns.cov(),
    )

    results = pd.DataFrame(
        {
            "Ticker": ticker_list,
            "Weight": weights,
        }
    )

    st.subheader(
        "Optimal Portfolio Weights"
    )

    st.dataframe(results)

    st.bar_chart(
        results.set_index("Ticker")
    )
