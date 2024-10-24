from src.transformer.transformer_component import TransformerConfig, TransformerLayer
import torch
import torch.nn as nn


class TradingEmbedding(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self._config = config
        self.input_embedding = nn.Linear(1, config.embed_dim)
        self.position_embeddings = nn.Embedding(config.window_size, config.embed_dim)
        self.layer_norm = nn.LayerNorm(config.embed_dim, eps=1e-12)
        self.dropout = nn.Dropout()

    def forward(self, input_ids):
        # Create position IDs for input sequence
        seq_length = input_ids.size(2)

        position_ids = torch.arange(seq_length, dtype=torch.int32, device=self._config.device).unsqueeze(0)
        # Create token and position embeddings
        input_tensor = input_ids.unsqueeze(-1)

        token_embeddings = self.input_embedding(input_tensor)
        position_embeddings = self.position_embeddings(position_ids)

        print('Token embedding', token_embeddings.shape)
        print('Position Embeddings', position_embeddings.shape)


        # # # Combine token and position embeddings
        embeddings = token_embeddings + position_embeddings
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings

class TradingTransformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.embeddings = TradingEmbedding(config)
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.attention_layer_size)])
        self.final_norm = nn.LayerNorm(config.embed_dim)
        self.output_layer = nn.Linear(config.embed_dim, config.output_dim)

    def forward(self, x):
        x = self.embeddings(x)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        x_pooled = x.mean(dim=1)  # Shape becomes (2, 768)

        x = self.output_layer(x_pooled)

        return x
