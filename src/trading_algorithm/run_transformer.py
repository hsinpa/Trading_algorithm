import torch
from torch.optim import Optimizer

from src.trading_algorithm.trading_transformer import TradingEmbedding
from src.transformer.transformer_component import TransformerConfig

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # A
    device = torch.device("mps") if torch.backends.mps.is_available() else device

    fake_data = torch.tensor([[50, 20, 30, 40, 900], [10, 40, 80, 8, 19400]], dtype=torch.float32)
    fake_data = fake_data.to(device)

    predict_date_length = 1
    window_size = predict_date_length * 5
    config = TransformerConfig(embed_dim=768, attention_head_size=12, attention_layer_size=6,
                               hidden_dropout_prob=0.1, window_size=window_size,
                               inference_mode=False, device=device)

    embedding = TradingEmbedding(config)

    transformer_model = embedding.to(device)
    transformer_model(fake_data)

# optimizer: Optimizer = torch.optim.AdamW(transformer.parameters(), lr=0.0004, weight_decay=0.1)
if __name__ == '__main__':
    print('Hello')
    # main()