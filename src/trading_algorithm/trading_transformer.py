from src.transformer.patch_embedding import PatchEmbedding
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
        self.embeddings = TradingEmbedding(config)
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.attention_layer_size)])
        self.final_norm = nn.LayerNorm(config.embed_dim)

        self.output_embedded_layer = nn.Linear(config.embed_dim, config.output_dim, bias=True)
        self.output_final_layer = nn.Linear(config.output_dim, config.output_dim)

    def forward(self, x):
        B, S, V = x.shape

        x = self._patch_embedding(x)

        # print('after _patch_embedding', x.shape)

        #
        for layer in self.layers:
            x = layer(x)

        # print('after attention', x.shape)
        #
        # B, F, P, PE = x.shape
        # x = x.view(B, F, P * PE)
        #
        # print('after view', x.is_contiguous())
        # # x = x.contiguous().view(x.size(0), x.size(1), -1)
        #
        x = self.final_norm(x)

        x = self.output_embedded_layer(x)
        x = x.view(B, S, self.config.patch_length, self.config.output_dim)
        x = x.mean(dim=2)
        # print('after output layer', x.is_contiguous())

        return x
