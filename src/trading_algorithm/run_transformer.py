import math

import numpy
import torch
from torch.optim import Optimizer
import yfinance as yf

from src.trading_algorithm.evaluation_helper import evaluate_model, calc_loss_batch, z_normalization, \
    calculate_num_patches
from src.trading_algorithm.trading_dataset import TradeDataSet, get_data_loader
from src.trading_algorithm.trading_transformer import TradingEmbedding, TradingTransformer
from src.transformer.transformer_component import TransformerConfig

def prepare_dataset(input_dates_size, output_dates_size, batch):
    # stock_symbols = ['AAPL']
    stock_symbols = ['AAPL', 'TSLA', 'MSFT']

    # Fetch historical stock price data using yfinance
    train_data = yf.download(' '.join(stock_symbols), start='2013-01-01', end='2024-08-01')
    validate_data = yf.download(' '.join(stock_symbols), start='2011-01-01', end='2012-12-30')

    train_data_loader = get_data_loader(train_data, input_dates_size=input_dates_size, stocks=stock_symbols,
                                        output_dates_size=output_dates_size, batch_size=batch, drop_last=True)
    validate_data_loader = get_data_loader(validate_data, stocks=stock_symbols, input_dates_size=input_dates_size,
                                           output_dates_size=output_dates_size, batch_size=batch)

    return train_data_loader, validate_data_loader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # A
    device = torch.device("mps") if torch.backends.mps.is_available() else device

    print(device)
    input_dates_size = 100
    output_dates_size = 5
    window_size = input_dates_size
    embed_dim = 256
    batch = 8
    num_epochs = 2
    patch_size = 10
    patch_stride = math.floor(patch_size / 1.5)
    patch_length = calculate_num_patches(window_size, patch_size, patch_stride, 0)
    patch_dim = embed_dim // patch_length

    initial_lr = 1e-10
    peak_lr = 1e-5

    print('patch_stride', patch_stride, 'patch_length', patch_length, 'patch_dim', patch_dim)
    train_data_loader, validate_data_loader = prepare_dataset(input_dates_size, output_dates_size, batch)

    config = TransformerConfig(embed_dim=embed_dim, output_dim=output_dates_size, batch_size=batch,
                            attention_head_size=8, attention_layer_size=12,
                            hidden_dropout_prob=0.1, window_size=window_size,
                               seq_len=7,
                            patch_stride=patch_stride, patch_size=patch_size, patch_length=patch_length,
                            patch_padding=0, masking=False, device=device)

    total_steps = len(train_data_loader) * num_epochs
    warm_up_steps = int(0.2 * total_steps)

    trading_transformer = TradingTransformer(config)
    transformer_model = trading_transformer.to(device)
    optimizer: Optimizer = torch.optim.AdamW(transformer_model.parameters(), weight_decay=0.1)
    lr_increment = (peak_lr - initial_lr) / warm_up_steps
    global_step = -1

    model_parameters = filter(lambda p: p.requires_grad, transformer_model.parameters())
    params = sum([numpy.prod(p.size()) for p in model_parameters])
    print('Model parameters', params)

    for epoch in range(num_epochs):
        transformer_model.train()

        for i, (input_batch, target_batch) in enumerate(train_data_loader):
            optimizer.zero_grad()
            global_step += 1

            if global_step < warm_up_steps:
                lr = initial_lr + global_step * lr_increment
            else:
                lr = peak_lr

            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            print(input_batch)
            loss = calc_loss_batch(transformer_model, input_batch, target_batch, device)

            if i % 10 == 0:
                print(f'train_loss: {loss}')

            loss.backward()
            optimizer.step()

        eval_loss = evaluate_model(model=transformer_model, val_loader=validate_data_loader, device=device)
        print(f'============== WARNING ==============')
        print(f'eval_loss: {eval_loss}')
        print(f'============== WARNING ==============')

# optimizer: Optimizer = torch.optim.AdamW(transformer.parameters(), lr=0.0004, weight_decay=0.1)
if __name__ == '__main__':
    main()