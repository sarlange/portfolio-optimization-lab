import yfinance as yf


def load_prices(tickers, start="2020-01-01", end=None):
    data = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    return data


def calculate_returns(data):
    returns = data.pct_change().dropna()
    return returns
