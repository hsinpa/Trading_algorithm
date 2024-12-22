import yfinance as yf

from src.dataset.create_dataset import create_whole_datafile, reset
from src.dataset.dataset_config import PLAYGROUND_SETS, MARKET_INDEX, PRODUCTION_SETS

directory_path = './assets/production'
input_dates_size = 100
output_dates_size = 5
reset(directory_path)

# Create Data
for stock_symbol in PRODUCTION_SETS:
    stock_set = [stock_symbol['stock']]
    stock_set.extend(MARKET_INDEX)
    yahoo_dataframe = yf.download(' '.join(stock_set), start=stock_symbol['start'], end=stock_symbol['end'])

    data_processor = create_whole_datafile(yahoo_dataframe, stock_set, input_dates_size, output_dates_size,
                                           directory_path=directory_path)