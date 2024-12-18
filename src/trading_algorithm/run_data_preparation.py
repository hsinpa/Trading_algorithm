import math

import torch
import yfinance as yf
import numpy as np

from src.trading_algorithm.evaluation_helper import z_normalization, revert_z_normalization
from src.trading_algorithm.trading_dataset import TradeDataSet, get_data_loader
from src.transformer.scale_component import get_dimension_distribute

# Define the stock symbol and time period


stock_symbols = ['^DJI']
# stock_symbols = ['AAPL', 'TSLA', 'MSFT']

input_dates_size = 4
output_dates_size = 1
batch = 1

input_size = 4096
output_size = 5
step = 4
p = 2
dimension = get_dimension_distribute(input_size, output_size, step, p)
print(dimension)


# Fetch historical stock price data using yfinance
# train_data = yf.download(' '.join(stock_symbols), start='2020-01-01', end='2020-01-10')
# validate_data = yf.download(' '.join(stock_symbols), start='2011-01-01', end='2011-04-30')
#
# full_data_array = train_data[['Open', 'High', 'Low', 'Close', 'Volume']].values
#
# data_set = TradeDataSet(train_data, stocks=stock_symbols,  input_dates_size=input_dates_size, output_dates_size=output_dates_size)
# train_data_loader = get_data_loader(train_data, stocks=stock_symbols, input_dates_size=input_dates_size, output_dates_size=output_dates_size, batch_size=batch, drop_last=True)
#

# for input_batch, target_batch in train_data_loader:
#     print('Input Batch', input_batch)


