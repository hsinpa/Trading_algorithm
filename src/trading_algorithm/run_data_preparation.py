import yfinance as yf
import numpy as np

from src.trading_algorithm.trading_dataset import TradeDataSet, get_data_loader

# Define the stock symbol and time period
stock_symbols = ['AAPL']

input_dates_size = 2
output_dates_size = 1
batch = 1

# Fetch historical stock price data using yfinance
train_data = yf.download(' '.join(stock_symbols), start='2020-01-01', end='2020-01-07')
validate_data = yf.download(' '.join(stock_symbols), start='2008-01-01', end='2008-04-30')

data_set = TradeDataSet(train_data, input_dates_size=input_dates_size, output_dates_size=output_dates_size)
# train_data_loader = get_data_loader(train_data, input_dates_size=input_dates_size, output_dates_size=output_dates_size, batch_size=batch, drop_last=True)
# validate_data_loader = get_data_loader(train_data, input_dates_size=input_dates_size, output_dates_size=output_dates_size, batch_size=batch)

# for input_batch, target_batch in train_data_loader:
#     print('Input Batch', input_batch.shape)
#     print('Target Batch', target_batch.shape)

# stock_data = stock_data[['Open', 'High', 'Low', 'Close', 'Volume']]


# print(stock_data[['Open', 'High', 'Low', 'Close', 'Volume']].values)

