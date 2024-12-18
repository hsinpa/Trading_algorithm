from src.transformer.patch_embedding import PatchEmbedding
from src.transformer.scale_component import ScaleLayer
from src.transformer.transformer_component import TransformerConfig, TransformerLayer
import torch
import torch.nn as nn


class TradingEmbedding(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self._config = config
        self.input_embedding = nn.Linear(config.window_size, config.embed_dim)
        self.extra_embedding = nn.Linear(config.window_size, config.embed_dim)

        # self.layer_norm = nn.LayerNorm(config.embed_dim, eps=1e-12)
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, input_ids):
        # Create position IDs for input sequence
        logits = input_ids[:, :-1, :]
        extra_row = input_ids[:, -1, :]  # Extra label row

        label_embeddings=  self.extra_embedding(extra_row)
        label_embeddings = label_embeddings.unsqueeze(1)  # Shape: [B, 1, E]

        logits_embedding = self.input_embedding(logits)
        token_embeddings = label_embeddings + logits_embedding

        # embeddings = self.layer_norm(token_embeddings)
        embeddings = self.dropout(token_embeddings)

        return embeddings

class TradingTransformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()

        self.config = config
        self._patch_embedding = PatchEmbedding(config)
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.attention_layer_size)])
        self.output_scale_layers = ScaleLayer(self.config.patch_length * self.config.embed_dim,
                                              self.config.output_dim, step=7, p=2.0)

    def forward(self, x):
        B, S, V = x.shape

        x = self._patch_embedding(x)

        # print('after _patch_embedding', x.shape)

        #
        for layer in self.layers:
            x = layer(x)
        # print('after attention', x.shape)

        x = x.view(B, S, self.config.patch_length * self.config.embed_dim)
        # print('after output layer', x.shape)

        x = self.output_scale_layers(x)

        return x
