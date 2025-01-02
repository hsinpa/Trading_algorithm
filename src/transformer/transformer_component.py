from dataclasses import dataclass

import torch
import torch.nn as nn

from src.transformer.attention_component import MultiHeadAttention, FullMultiHeadAttention


@dataclass
class TransformerConfig:
    batch_size: int
    seq_len: int
    embed_dim: int
    window_size: int
    output_dim: int

    patch_length: int
    patch_size: int
    patch_stride: int
    patch_padding: int

    attention_head_size: int
    attention_layer_size: int
    hidden_dropout_prob: float

    masking: bool
    device: torch.device


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(config.embed_dim)
        self.layer_norm_2 = nn.LayerNorm(config.embed_dim)

        self.attentions = FullMultiHeadAttention(window_size=config.window_size, embed_dim=config.embed_dim,
                                            num_heads=config.attention_head_size, mask=config.masking)

        self.feed_forward = FeedForward(hidden_size=config.embed_dim, intermediate_size=config.embed_dim * 4, output_size=config.embed_dim,
                                        hidden_dropout_prob=0)

        self.drop_shortcut = nn.Dropout(p=config.hidden_dropout_prob)

    def forward(self, x):
        shortcut = x

        # Attention
        x = self.layer_norm_1(x)
        x = self.attentions(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        # Linear
        shortcut = x
        x = self.layer_norm_2(x)
        x = self.feed_forward(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x

class FeedForward(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, output_size: int, hidden_dropout_prob: float):
        super().__init__()
        self.linear_1 = nn.Linear(hidden_size, intermediate_size)
        self.linear_2 = nn.Linear(intermediate_size, output_size)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def forward(self, x):
        x = self.linear_1(x)
        x = self.gelu(x)
        x = self.linear_2(x)
        x = self.dropout(x)
        return x

