from datasets import load_from_disk
import yfinance as yf

from src.dataset.create_dataset import create_whole_datafile, reset
from src.dataset.dataset_config import PLAYGROUND_SETS, MARKET_INDEX, PRODUCTION_SETS
from src.dataset.process_dataset import get_data_loader

directory_path = './assets/playground'
input_dates_size = 100
output_dates_size = 5
batch_size = 32
reset(directory_path)

# Create Data
for stock_symbol in PLAYGROUND_SETS:
    stock_set = [stock_symbol['stock']]
    # stock_set.extend(MARKET_INDEX)
    yahoo_dataframe = yf.download(' '.join(stock_set), start=stock_symbol['start'], end=stock_symbol['end'])

    data_processor = create_whole_datafile(yahoo_dataframe, stock_set, input_dates_size, output_dates_size,
                                           directory_path=directory_path)

# Process Data
# train_data_loader, validate_data_loader, test_data_loader = get_data_loader(directory_path, batch_size)
#
# for input_batch in train_data_loader:
#     pass
