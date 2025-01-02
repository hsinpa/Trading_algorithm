from src.transformer.learnable_pooling import LearnedQueryPooling
from src.transformer.patch_embedding import PatchEmbedding
from src.transformer.positional_encoding import LearnablePositionalEmbedding
from src.transformer.scale_component import ScaleLayer
from src.transformer.transformer_component import TransformerConfig, TransformerBlock, FeedForward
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

        self.input_embedding = FeedForward(hidden_size=config.seq_len, intermediate_size=config.embed_dim, output_size=config.embed_dim,
                                        hidden_dropout_prob=config.hidden_dropout_prob)
        self.positional_embedding = LearnablePositionalEmbedding(max_len=config.window_size, d_model=config.embed_dim, device=config.device)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.attention_layer_size)])

        self.output_scale_layers = ScaleLayer(input_size=self.config.embed_dim, output_size=config.seq_len, step=4, p=2.0)
        self.learnable_pooling = LearnedQueryPooling(embedding_dim=config.embed_dim, num_queries=5, num_heads=8)


    def forward(self, x):
        B, S, V = x.shape
        x.transpose_(1, 2)

        x = self.input_embedding(x)

        x = self.positional_embedding(x)

        #
        for layer in self.layers:
            x = layer(x)

        #print('x', x.shape)

        x = self.learnable_pooling(x)
        # print('learnable_pooling', x.shape)

        x = self.output_scale_layers(x)
        # print('output_scale_layers', x.shape)

        x.transpose_(1, 2)

        return x
