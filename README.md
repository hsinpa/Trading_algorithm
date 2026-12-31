# Trading algorithm

A Transformer written in PyTorch that reads the last 100 trading days of a stock and predicts the next 5.

## Architecture

The input has 6 rows, and each row is one kind of value over the same 100 days:

| 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Open | High | Low | Close | SOX | Volume |

```mermaid
flowchart TB
  input["6 rows,<br/>100 days each"] --> embed["96 patches,<br/>16 per row"]
  embed --> blocks["12 Transformer<br/>blocks"]
  blocks --> scale["Output layers,<br/>row by row"]
  scale --> output["6 rows,<br/>next 5 days each"]
```

- **Standardization:** each row uses its own average and deviation, which also turn the output back into real prices.
- **Patches:** each row is cut into 16 patches of 10 days, and each patch becomes a token of 512 dims.
- **Embeddings:** every token gets a position embedding and a row embedding.
- **Transformer blocks:** 12 blocks with 8 attention heads and a causal mask.
- **Output layers:** the patches of each row are joined and reduced step by step: 8,192 → 6,670 → 3,599 → 1,288 → 305 → 48 → 5.
- **Loss:** the squared error for the prices, and the absolute error for the volume.

## Where to find it

| Part | File |
|---|---|
| Stocks and market indexes | [dataset_config.py](src/dataset/dataset_config.py) |
| Dataset | [create_dataset.py](src/dataset/create_dataset.py), [process_dataset.py](src/dataset/process_dataset.py) |
| Standardization and loss | [evaluation_helper.py](src/trading_algorithm/evaluation_helper.py) |
| Extra loss parts | [loss_function.py](src/trading_algorithm/loss_function.py) |
| Patches and embeddings | [patch_embedding.py](src/transformer/patch_embedding.py) |
| Attention | [attention_component.py](src/transformer/attention_component.py) |
| Transformer block | [transformer_component.py](src/transformer/transformer_component.py) |
| Output layers | [scale_component.py](src/transformer/scale_component.py) |
| Model | [trading_transformer.py](src/trading_algorithm/trading_transformer.py) |
| Training | [run_new_transformer.py](src/trading_algorithm/run_new_transformer.py) |

## Run

```bash
pip install -r requirements.txt

# 1. Download the prices and create the dataset
python -m src.dataset.run_playground_dataset

# 2. In run_new_transformer.py, set directory_path to ./assets/production, then train
python -m src.trading_algorithm.run_new_transformer
```

## Papers

- [iTransformer](https://arxiv.org/abs/2310.06625)
- [PatchTST](https://arxiv.org/abs/2211.14730)
