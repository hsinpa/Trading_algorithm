
import numpy
import torch
from pandas import DataFrame
from torch.utils.data import Dataset, DataLoader

from src.trading_algorithm.stock_data_table import STOCK_COMPANY_IDS


def get_separate_chunk(chunks: numpy.array, container: list[torch.tensor],  date_index, stocks: list[str]):
    stock_size = len(stocks)
    for stock_index in range(stock_size):
        stock_id = STOCK_COMPANY_IDS[stocks[stock_index]]
        open_index = stock_index
        high_index = stock_size + stock_index
        low_index = (stock_size * 2) +stock_index
        close_index = (stock_size * 3) +stock_index
        volume_index = (stock_size * 4) +stock_index

        container[stock_index][0][date_index] = chunks[open_index] # Open
        container[stock_index][1][date_index] = chunks[high_index] # High
        container[stock_index][2][date_index] = chunks[low_index] # Low
        container[stock_index][3][date_index] = chunks[close_index] # Close
        container[stock_index][4][date_index] = chunks[volume_index] # Volume

        # Company label
        container[stock_index][5][0] = stock_id


class TradeDataSet(Dataset):
    def __init__(self, data: DataFrame, stocks: list[str], input_dates_size: int, output_dates_size: int):
        stock_size = len(stocks)
        self._input_ids = []
        self._target_ids = []

        full_data_array = data[['Open', 'High', 'Low', 'Close', 'Volume']].values
        stripe = 5 # 'Open', 'High', 'Low', 'Close', 'Volume'

        for i in range(0, len(full_data_array), 1):
            input_chunk = full_data_array[i:i + input_dates_size]
            target_chunk = full_data_array[i + input_dates_size: i + input_dates_size + output_dates_size]

            if len(target_chunk) < output_dates_size:
                break

            # stripe + 1, for additional column to insert company label
            accumulate_input_chunk = [torch.tensor(numpy.zeros([stripe + 1, input_dates_size]), dtype=torch.float32) for i in range(stock_size)]
            accumulate_output_chunk = [torch.tensor(numpy.zeros([stripe + 1, output_dates_size]), dtype=torch.float32) for i in range(stock_size)]

            for x in range(0, len(input_chunk), 1):
                x_chunk = numpy.asarray([input_chunk[x][i:i + stripe] for i in range(0, len(input_chunk[x]), stripe)]).flatten()
                get_separate_chunk(x_chunk, accumulate_input_chunk, x, stocks)


            for y in range(0, len(target_chunk), 1):
                y_chunk = numpy.asarray([target_chunk[y][i:i + stripe] for i in range(0, len(target_chunk[y]), stripe)]).flatten()
                get_separate_chunk(y_chunk, accumulate_output_chunk, y, stocks)

            self._input_ids.extend(accumulate_input_chunk)
            self._target_ids.extend(accumulate_output_chunk)

    def __len__(self):
        return len(self._input_ids)

    def __getitem__(self, idx):
        return self._input_ids[idx], self._target_ids[idx]


def get_data_loader(data: DataFrame, stocks: list[str], input_dates_size: int, output_dates_size: int, batch_size: int,
                    shuffle: bool= True, drop_last: bool = False) -> DataLoader:
    stock_dataset = TradeDataSet(data, stocks, input_dates_size, output_dates_size)

    return DataLoader(stock_dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
