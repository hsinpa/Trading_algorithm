import math
import os
import random
import numpy
from pandas import DataFrame

from src.dataset.data_type import StockDataType


def get_separate_chunk(chunks: numpy.array, container: numpy.ndarray, date_index, stocks: list[str], y_label: bool):
    stock_size = len(stocks)
    container[0][date_index] = chunks[0]  # Open
    container[1][date_index] = chunks[int(stock_size)]  # High
    container[2][date_index] = chunks[int(2 * stock_size)]  # Low
    container[3][date_index] = chunks[int(3 * stock_size)]   # Close
    container[4][date_index] = chunks[int(4 * stock_size)]  # Volume
    if y_label is False:
        for stock_index in range(stock_size - 1):
            container[5 + stock_index ][date_index] = chunks[(3 * stock_size) + stock_index] # Close


    # Force the Volume to be the last row, for easier operation later
    container[[4, -1], :] = container[[-1, 4], :]

def reset(directory_path: str):
    train_file = f'{directory_path}/train.txt'
    validation_file = f'{directory_path}/validation.txt'
    test_file = f'{directory_path}/test.txt'

    for file in [train_file, validation_file, test_file]:
        os.makedirs(os.path.dirname(file), exist_ok=True)
        with open(file, 'w') as file:
            pass  # No content is written, effectively clearing the file

def append_to_file(file_path: str, data: str):
    # Open the file in append mode ('a') and write the new line
    with open(file_path, 'a') as file:
        file.write(data + '\n')  # Add a newline character at the end


def split_data(data, val_size, test_size):
    """
    Split data into train, validation, and test sets, prioritizing validation and test sizes.

    Args:
        data (array-like): The data to split.
        val_size (int): The number of samples in the validation set.
        test_size (int): The number of samples in the test set.

    Returns:
        tuple: train_data, val_data, test_data
    """
    if len(data) < val_size + test_size:
        raise ValueError("Dataset is too small to allocate the desired validation and test sets.")

    # Shuffle the data to ensure randomness (optional)
    # data = numpy.random.permutation(data)

    # Split the data
    val_data = data[:val_size]
    test_data = data[val_size:val_size + test_size]
    train_data = data[val_size + test_size:]

    return train_data, val_data, test_data


def create_datafile(data: numpy.ndarray, stocks: list[str], input_dates_size: int, output_dates_size: int,
                    target_file: str):
    stock_id = stocks[0]
    stock_size = len(stocks)
    stripe = 5 # 'Open', 'High', 'Low', 'Close', 'Volume'
    supplement_stock = stock_size - 1

    for i in range(0, len(data), 1):
        input_chunk = data[i:i + input_dates_size]
        target_chunk = data[i + input_dates_size: i + input_dates_size + output_dates_size]

        if len(target_chunk) < output_dates_size:
            break

        accumulate_input_chunk = numpy.zeros([stripe + supplement_stock, input_dates_size], dtype=numpy.float32)
        accumulate_output_chunk = numpy.zeros([stripe, output_dates_size], dtype=numpy.float32)
        #
        for x in range(0, len(input_chunk), 1):
            x_chunk = numpy.asarray([input_chunk[x][i:i + stripe] for i in range(0, len(input_chunk[x]), stripe)]).flatten()
            get_separate_chunk(x_chunk, accumulate_input_chunk, x, stocks, False)

        for y in range(0, len(target_chunk), 1):
            y_chunk = numpy.asarray([target_chunk[y][i:i + stripe] for i in range(0, len(target_chunk[y]), stripe)]).flatten()
            get_separate_chunk(y_chunk, accumulate_output_chunk, y, stocks, True)

        stock_data_type = StockDataType(stock_id=stock_id,
                                        x_data=accumulate_input_chunk.tolist(),
                                        y_data=accumulate_output_chunk.tolist())

        append_to_file(target_file, stock_data_type.model_dump_json())


def create_whole_datafile(data: DataFrame, stocks: list[str], input_dates_size: int, output_dates_size: int,
                          directory_path: str):
    full_data_array = data[['Open', 'High', 'Low', 'Close', 'Volume']].values
    full_data_length = len(full_data_array)

    train_file = f'{directory_path}/train.txt'
    validation_file = f'{directory_path}/validation.txt'
    test_file = f'{directory_path}/test.txt'

    # Define the split sizes
    val_ratio = 0.1
    test_ratio = 0.1


    train_data, val_data, test_data = split_data(full_data_array,
                                                 math.ceil(full_data_length * val_ratio),
                                                 math.ceil(full_data_length * test_ratio) )
    print("Full data length: ", len(train_data))
    print("Val length: ", len(val_data))
    print("Test length: ", len(test_data))

    create_datafile(train_data, stocks, input_dates_size, output_dates_size, train_file)
    create_datafile(val_data, stocks, input_dates_size, output_dates_size, validation_file)
    create_datafile(test_data, stocks, input_dates_size, output_dates_size, test_file)