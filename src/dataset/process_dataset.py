import json

from datasets import Dataset, Features, Value
from torch.utils.data import DataLoader
from src.dataset.data_type import StockDataType
from datasets import disable_caching
disable_caching()

class DataProcessor:
    def __init__(self, file_path: str, shuffle: bool):
        self._file_path = file_path
        self._shuffle = shuffle

    def get_data_loader(self):
        # features: Features = Features(
        #     {'data': Value(dtype='float32', id=None),
        #      'label': Value(dtype='float32', id=None),
        #      'stock_id': Value(dtype='string', id=None),
        #      }
        # )
        ds = Dataset.from_generator(self._huggingface_data_gen).with_format("torch")
        # cache_delete = ds.cleanup_cache_files()

        if self._shuffle:
            ds = ds.shuffle()
        return ds

    def _huggingface_data_gen(self):
        with open(self._file_path) as f:
            for line in f:
                stock_type = StockDataType(**json.loads(line))
                yield {"data": stock_type.x_data, "label": stock_type.y_data, 'stock_id': stock_type.stock_id}


def get_data_loader(directory_path: str, batch_size: int):
    train_file = f'{directory_path}/train.txt'
    validation_file = f'{directory_path}/validation.txt'
    test_file = f'{directory_path}/test.txt'

    train_data = DataProcessor(train_file, shuffle=True).get_data_loader()
    validation_data = DataProcessor(validation_file, shuffle=True).get_data_loader()
    test_data = DataProcessor(test_file, shuffle=True).get_data_loader()

    return (DataLoader(train_data, batch_size=batch_size,  drop_last=True),
            DataLoader(validation_data, batch_size=batch_size, drop_last=True),
            DataLoader(test_data, batch_size=batch_size, drop_last=True))