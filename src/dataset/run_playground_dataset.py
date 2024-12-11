from datasets import load_from_disk
import yfinance as yf
from src.dataset.dataset_config import PLAYGROUND_SETS, MARKET_INDEX

#
# for index, candidate_set in enumerate(PLAYGROUND_SETS):
#     stock_symbol = candidate_set['stock']
#     stock_start = candidate_set['start']
#     stock_end = candidate_set['end']
#
#     symbols = [stock_symbol]
#     # symbols.extend(MARKET_INDEX)
#     # train_data = yf.download(' '.join(symbols), start=stock_start, end=stock_end)
#     print(yf.Tickers(' '.join(symbols)).tickers[stock_symbol].income_stmt.values)
#     # tickers = yf.Tickers(' '.join(symbols)).download(start=stock_start, end=stock_end)

