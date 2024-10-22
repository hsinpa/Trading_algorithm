import yfinance as yf
import numpy as np

from src.trading_algorithm.trading_dataset import TradeDataSet

# Define the stock symbol and time period
stock_symbols = ['AAPL']
start_date = '2024-01-01'
end_date = '2024-01-10'

# Fetch historical stock price data using yfinance
stock_data = yf.download(' '.join(stock_symbols), start=start_date, end=end_date)
# stock_data = stock_data[['Open', 'High', 'Low', 'Close', 'Volume']]

dataset = TradeDataSet(stock_data, input_dates_size=2, output_dates_size=2)
# print(stock_data[['Open', 'High', 'Low', 'Close', 'Volume']].values)