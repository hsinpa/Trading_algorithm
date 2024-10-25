from itertools import accumulate

import numpy
import torch
from pandas import DataFrame
from torch.utils.data import Dataset, DataLoader

def get_separate_chunk(chunks: numpy.array, container: numpy.array, index: int):
    container[0][index] = chunks[0] # Open
    container[1][index] = chunks[1] # High
    container[2][index] = chunks[2] # Low
    container[3][index] = chunks[3] # Close
    # container[4][index] = chunks[4] # Volume

class TradeDataSet(Dataset):
    def __init__(self, data: DataFrame, input_dates_size: int, output_dates_size: int):
        self._input_ids = []
        self._target_ids = []

        full_data_array = data[['Open', 'High', 'Low', 'Close']].values
        stripe = 5
        full_data_array = data[['Open', 'High', 'Low', 'Close', 'Volume']].values

        stripe = 5 # 'Open', 'High', 'Low', 'Close', 'Volume'

        for i in range(0, len(full_data_array), 1):
            input_chunk = full_data_array[i:i + input_dates_size]
            target_chunk = full_data_array[i + input_dates_size: i + input_dates_size + output_dates_size]

            if len(target_chunk) < output_dates_size:
                break

            accumulate_input_chunk = numpy.empty([input_chunk.shape[1], input_dates_size])
            accumulate_output_chunk = numpy.empty([input_chunk.shape[1], output_dates_size])

            for x in range(0, len(input_chunk), 1):
                x_chunk = numpy.asarray([input_chunk[x][i:i + stripe] for i in range(0, len(input_chunk[x]), stripe)]).flatten()
                get_separate_chunk(x_chunk, accumulate_input_chunk, x)

            for y in range(0, len(target_chunk), 1):
                y_chunk = numpy.asarray([target_chunk[y][i:i + stripe] for i in range(0, len(target_chunk[y]), stripe)]).flatten()
                get_separate_chunk(y_chunk, accumulate_output_chunk, y)

            self._input_ids.append(torch.tensor(accumulate_input_chunk, dtype=torch.float32 ) )
            self._target_ids.append(torch.tensor(accumulate_output_chunk, dtype=torch.float32))


    def __len__(self):
        return len(self._input_ids)

    def __getitem__(self, idx):
        return self._input_ids[idx], self._target_ids[idx]


def get_data_loader(data: DataFrame, input_dates_size: int, output_dates_size: int, batch_size: int,
                    shuffle: bool= True, drop_last: bool = False) -> DataLoader:
    stock_dataset = TradeDataSet(data, input_dates_size, output_dates_size)

    return DataLoader(stock_dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
