from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.transformer.itransformer_component import FullAttention


def scaled_dot_product_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                                 mask: torch.Tensor = None):
    dim_k = key.size(-1)
    scores = torch.bmm(query, key.transpose(2, 1)) / sqrt(dim_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    weights = F.softmax(scores, dim=-1)

    attn_outputs = torch.bmm(weights, value)

    return attn_outputs


class MultiHeadAttention(nn.Module):
    def __init__(self, window_size: int, embed_dim: int, num_heads: int, mask: bool):
        super().__init__()
        head_dim = embed_dim // num_heads
        self.heads = nn.ModuleList(
            [AttentionHead(window_size, embed_dim, head_dim, mask) for _ in range(num_heads)]
        )
        self.output_linear = nn.Linear(embed_dim, embed_dim)

    def forward(self, hidden_state):
        x = torch.cat([h(hidden_state) for h in self.heads], dim=-1)
        x = self.output_linear(x)
        return x


class AttentionHead(nn.Module):
    def __init__(self, window_size: int, embed_dim: int, head_dim: int, mask: bool = False):
        super().__init__()
        self.is_masking = mask
        self.head_dim = head_dim
        self.q = nn.Linear(embed_dim, head_dim)
        self.k = nn.Linear(embed_dim, head_dim)
        self.v = nn.Linear(embed_dim, head_dim)

        attention_mask = torch.tril(torch.ones(window_size, window_size)).unsqueeze(0)
        self.register_buffer("mask", attention_mask)

    def forward(self, hidden_state):
        attn_outputs = scaled_dot_product_attention(self.q(hidden_state), self.k(hidden_state), self.v(hidden_state))

        return attn_outputs


# Change from ITransformer's repository
class IAttentionHead(nn.Module):
    def __init__(self, window_size: int, embed_dim: int, head_dim: int, mask: bool = False):
        super().__init__()
        self.is_masking = mask
        self.head_dim = head_dim

        self.full_attention = FullAttention()
        self.q = nn.Linear(embed_dim, head_dim)
        self.k = nn.Linear(embed_dim, head_dim)
        self.v = nn.Linear(embed_dim, head_dim)

    def forward(self, hidden_state):
        queries = self.q(hidden_state)
        keys = self.k(hidden_state)
        values = self.v(hidden_state)

        out = self.full_attention(
            queries,
            keys,
            values,
        )

        return out


class FullMultiHeadAttention(nn.Module):
    def __init__(self, feature_size:int, patch_size: int, embed_dim: int, num_heads: int, mask: bool):
        super().__init__()
        self.has_mask = mask
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim
        self.w_q = nn.Linear(embed_dim, embed_dim)
        self.w_k = nn.Linear(embed_dim, embed_dim)
        self.w_v = nn.Linear(embed_dim, embed_dim)

        attention_mask = torch.tril(torch.ones(feature_size * patch_size, feature_size * patch_size)).unsqueeze(0)
        self.register_buffer("mask", attention_mask)

        self.output_linear = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, hidden_state):
        B, N, E = hidden_state.shape

        queries = self.w_q(hidden_state)
        values = self.w_v(hidden_state)
        keys = self.w_k(hidden_state)

        keys = keys.view(B, N, self.num_heads, self.head_dim)
        values = values.view(B, N, self.num_heads, self.head_dim)
        queries = queries.view(B, N, self.num_heads, self.head_dim)

        # Transpose to B, num_heads, N, head_dim
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)
        queries = queries.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)

        if self.has_mask:
            attn_scores = attn_scores.masked_fill(self.mask == 0, float("-inf"))

        attn_weights = torch.softmax(attn_scores / sqrt(self.head_dim), dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Transpose back to B, N, num_heads, head_dim
        # Concat head_dim to embed_dim
        x = (attn_weights @ values).transpose(1, 2).contiguous().view(B, N, self.embed_dim)
        x = self.output_linear(x)

        return x