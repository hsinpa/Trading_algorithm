from src.transformer.transformer_component import TransformerConfig, TransformerLayer
import torch
import torch.nn as nn


class TradingEmbedding(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self._config = config
        self.input_embedding = nn.Linear(config.window_size, config.embed_dim)
        # self.layer_norm = nn.LayerNorm(config.embed_dim, eps=1e-12)
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, input_ids):
        # Create position IDs for input sequence

        token_embeddings = self.input_embedding(input_ids)

        # embeddings = self.layer_norm(token_embeddings)
        embeddings = self.dropout(token_embeddings)

        return embeddings

class TradingTransformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.embeddings = TradingEmbedding(config)
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.attention_layer_size)])
        self.final_norm = nn.LayerNorm(config.embed_dim)
        self.output_layer = nn.Linear(config.embed_dim, config.output_dim, bias=True)

    def forward(self, x):
        x = self.embeddings(x)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        x = self.output_layer(x)

        return x
