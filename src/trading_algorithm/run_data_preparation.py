import yfinance as yf
import numpy as np

# Define the stock symbol and time period
stock_symbol = 'AAPL'
start_date = '2024-01-01'
end_date = '2024-01-10'

# Fetch historical stock price data using yfinance
stock_data = yf.download(stock_symbol, start=start_date, end=end_date)
stock_data = stock_data[['Open', 'High', 'Low', 'Close', 'Volume']]

print(stock_data)