import yfinance as yf
import os

def fetch_stock_data(ticker, start_date, end_date):
    """
    Fetch stock data (closing prices) from Yahoo Finance.
    """
    data = yf.download(ticker, start=start_date, end=end_date)
    if data.empty:
        raise ValueError(f"No data found for ticker {ticker} between {start_date} and {end_date}.")
    data = data[['Close']]
    data.dropna(inplace=True)
    return data

def save_data(df, ticker):
    os.makedirs('data', exist_ok=True)
    df.to_csv(f'data/{ticker}_data.csv')
