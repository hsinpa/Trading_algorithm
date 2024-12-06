from itertools import accumulate

import numpy
import torch
from pandas import DataFrame
from torch.utils.data import Dataset, DataLoader

from src.trading_algorithm.evaluation_helper import z_normalization


def get_separate_chunk(chunks: numpy.array, container: list[torch.tensor],  date_index, stock_size: int):
    for stock_index in range(stock_size):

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


class TradeDataSet(Dataset):
    def __init__(self, data: DataFrame, stock_size: int, input_dates_size: int, output_dates_size: int):
        self._input_ids = []
        self._target_ids = []

        full_data_array = data[['Open', 'High', 'Low', 'Close', 'Volume']].values
        stripe = 5 # 'Open', 'High', 'Low', 'Close', 'Volume'

        # Z Normalization on vertical axis
        # self._normalized_mean = numpy.mean(full_data_array, axis=0)
        # self._normalized_std = numpy.std(full_data_array, axis=0)
        # x_normalized = (full_data_array - self._normalized_mean) / (self._normalized_std + 1e-5)  # Adding a small epsilon for numerical stability

        for i in range(0, len(full_data_array), 1):
            input_chunk = full_data_array[i:i + input_dates_size]
            target_chunk = full_data_array[i + input_dates_size: i + input_dates_size + output_dates_size]

            if len(target_chunk) < output_dates_size:
                break


            # num_splits = input_chunk.shape[1] // stripe
            # split_points = [stripe * i for i in range(1, num_splits)]  # [5, 10]
            # tensors = numpy.split(input_chunk, split_points, axis=1)
            #
            # # Check the shapes of the resulting tensors
            # for i, t in enumerate(tensors):
            #     print(f"Shape of tensor {i + 1}: {t.shape}")

            accumulate_input_chunk = [torch.tensor(numpy.empty([5, input_dates_size]), dtype=torch.float32) for i in range(stock_size)]
                        # accumulate_output_chunk = numpy.empty([input_chunk.shape[1], output_dates_size])
            #
            print("TradeDataSet")
            print(input_chunk)

            print("x_chunk")
            for x in range(0, len(input_chunk), 1):
                x_chunk = numpy.asarray([input_chunk[x][i:i + stripe] for i in range(0, len(input_chunk[x]), stripe)]).flatten()
                print(x_chunk)

                get_separate_chunk(x_chunk, accumulate_input_chunk, x, stock_size)
                # print('input_tensor_chunks')
                # print(input_tensor_chunks)

            print("accumulate_input_chunk")
            print(accumulate_input_chunk)
            #
            # for y in range(0, len(target_chunk), 1):
            #     y_chunk = numpy.asarray([target_chunk[y][i:i + stripe] for i in range(0, len(target_chunk[y]), stripe)]).flatten()
            #     get_separate_chunk(y_chunk, accumulate_output_chunk, y)


            self._input_ids.extend(accumulate_input_chunk)
            # self._target_ids.append(torch.tensor(accumulate_output_chunk, dtype=torch.float32))

        print("_input_ids")
        print(self._input_ids)
    def _get_single_chunk(self, input_chunk: numpy.ndarray, target_chunk: numpy.ndarray, stripe: int):
        input_split_points = [stripe * i for i in range(1, input_chunk.shape[1] // stripe)]  # [5, 10]
        input_split_chunk = numpy.split(input_chunk, input_split_points, axis=1)

        target_split_points = [stripe * i for i in range(1, input_chunk.shape[1] // stripe)]  # [5, 10]
        target_split_chunk = numpy.split(target_chunk, target_split_points, axis=1)

        # accumulate_input_chunk = numpy.empty([input_chunk.shape[1], input_dates_size])
        # for i, t in enumerate(input_split_chunk):
        #
        #     print(f"Shape of tensor {i + 1}: {t.shape}")

    def __len__(self):
        return len(self._input_ids)

    def __getitem__(self, idx):
        return self._input_ids[idx], self._target_ids[idx]


def get_data_loader(data: DataFrame, stock_size: int, input_dates_size: int, output_dates_size: int, batch_size: int,
                    shuffle: bool= True, drop_last: bool = False) -> DataLoader:
    stock_dataset = TradeDataSet(data, stock_size, input_dates_size, output_dates_size)

    return DataLoader(stock_dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
