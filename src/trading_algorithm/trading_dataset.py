from itertools import accumulate

import numpy
import torch
from pandas import DataFrame
from torch.utils.data import Dataset, DataLoader


class TradeDataSet(Dataset):
    def __init__(self, data: DataFrame, input_dates_size: int, output_dates_size: int):
        self._input_ids = []
        self._target_ids = []

        full_data_array = data[['Open', 'High', 'Low', 'Close', 'Volume']].values
        stripe = 5
        close_data_index = 3

        for i in range(0, len(full_data_array), 1):
            input_chunk = full_data_array[i:i + input_dates_size]
            target_chunk = full_data_array[i + input_dates_size + 1: i + input_dates_size + 1 + output_dates_size]

            if len(target_chunk) < output_dates_size:
                break

            accumulate_input_chunk = []
            accumulate_output_chunk = []

            for x in range(0, len(input_chunk), 1):
                x_chunk = [input_chunk[x][i:i + stripe] for i in range(0, len(input_chunk[x]), stripe)]
                accumulate_input_chunk.extend(x_chunk)

            for y in range(0, len(target_chunk), 1):
                y_chunk = [target_chunk[y][i + close_data_index] for i in range(0, len(target_chunk[y]), stripe)]
                accumulate_output_chunk.extend(y_chunk)

            self._input_ids.append(torch.tensor(numpy.asarray(accumulate_input_chunk).flatten(), dtype=torch.float32 ) )
            self._target_ids.append(torch.tensor(numpy.asarray(accumulate_output_chunk).flatten(), dtype=torch.float32))


    def __len__(self):
        return len(self._input_ids)

    def __getitem__(self, idx):
        return self._input_ids[idx], self._target_ids[idx]


def get_data_loader(data: DataFrame, input_dates_size: int, output_dates_size: int, batch_size: int,
                    shuffle: bool= True, drop_last: bool = False) -> DataLoader:
    stock_dataset = TradeDataSet(data, input_dates_size, output_dates_size)

    return DataLoader(stock_dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
