import torch
from sympy.codegen.ast import float32
from torch import nn
from torch.optim import Optimizer
import yfinance as yf
import numpy as np

from src.trading_algorithm.evaluation_helper import evaluate_model, calc_loss_batch
from src.trading_algorithm.trading_dataset import TradeDataSet, get_data_loader
from src.trading_algorithm.trading_transformer import TradingEmbedding, TradingTransformer
from src.transformer.transformer_component import TransformerConfig

def prepare_dataset(input_dates_size, output_dates_size, batch):
    stock_symbols = ['AAPL']

    # Fetch historical stock price data using yfinance
    train_data = yf.download(' '.join(stock_symbols), start='2012-01-01', end='2024-01-30')
    validate_data = yf.download(' '.join(stock_symbols), start='2007-01-1', end='2009-12-30')

    train_data_loader = get_data_loader(train_data, input_dates_size=input_dates_size,
                                        output_dates_size=output_dates_size, batch_size=batch, drop_last=True)
    validate_data_loader = get_data_loader(validate_data, input_dates_size=input_dates_size,
                                           output_dates_size=output_dates_size, batch_size=batch)

    return train_data_loader, validate_data_loader

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # A
    device = torch.device("mps") if torch.backends.mps.is_available() else device

    print(device)
    input_dates_size = 100
    output_dates_size = 5
    window_size = input_dates_size
    batch = 64
    num_epochs = 5

    train_data_loader, validate_data_loader = prepare_dataset(input_dates_size, output_dates_size, batch)

    config = TransformerConfig(embed_dim=2048, output_dim=output_dates_size,
                               attention_head_size=8, attention_layer_size=12,
                               hidden_dropout_prob=0.1, window_size=window_size,
                               masking=False, device=device)


    trading_transformer = TradingTransformer(config)
    transformer_model = trading_transformer.to(device)
    optimizer: Optimizer = torch.optim.AdamW(transformer_model.parameters(), lr=0.004, weight_decay=0.1)

    for epoch in range(num_epochs):
        transformer_model.train()

        for i, (input_batch, target_batch) in enumerate(train_data_loader):
            # input_batch, target_batch = input_batch.to(device=device), target_batch.to(device=device)
            optimizer.zero_grad()

            loss = calc_loss_batch(transformer_model, input_batch, target_batch, device)

            if i % 20 == 0:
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