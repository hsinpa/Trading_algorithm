import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np

stock_symbols = ['AAPL']

input_dates_size = 4
output_dates_size = 1
batch = 1

output_size = 5

# Fetch historical stock price data using yfinance
train_data = yf.download(' '.join(stock_symbols), start='2023-01-01', end='2024-12-31')
full_data_array = train_data[['Close']].values
stop_index = len(full_data_array)- 100 - 1
close_data_y = []
close_data_x = np.arange(0, 100)

for i in full_data_array[-100:]:
    close_data_y.append(i[0])

close_data_y = np.asarray(close_data_y, dtype=np.float16)
plt.plot(close_data_x, close_data_y)  # Plot the chart
plt.show()  # display
