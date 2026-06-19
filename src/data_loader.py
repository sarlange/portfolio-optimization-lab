import yfinance as yf
import pandas as pd


def load_prices(tickers, start="2020-01-01"):
    data = yf.download(
        tickers,
        start=start,
        auto_adjust=True
    )["Close"]

    return data


def calculate_returns(data):
    return data.pct_change().dropna()
