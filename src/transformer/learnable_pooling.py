import torch
import torch.nn as nn


class LearnedQueryPooling(nn.Module):
    """
    Pooling that uses K learned queries. Each query attends over (B, L, D)
    and outputs one vector per query -> total shape (B, K, D).
    """

    def __init__(self, embedding_dim, num_queries=5, num_heads=1):
        super().__init__()
        self.num_queries = num_queries

        # Initialize queries as learnable parameters: (K, D)
        self.queries = nn.Parameter(torch.randn(num_queries, embedding_dim))

        # Use MultiheadAttention for "query attends to (key, value)"
        # batch_first=True => input/output shape is (B, L, D).
        self.attn = nn.MultiheadAttention(embedding_dim, num_heads, batch_first=True)

    def forward(self, x):
        """
        x: (B, L, D) - the tokens/embeddings of each sequence
        Returns: (B, K, D) - K "pooled" outputs per batch element
        """
        B = x.size(0)

        # We want to apply the same K queries to each batch element.
        # Repeat the queries for each batch as (B, K, D).
        queries_expanded = self.queries.unsqueeze(0).expand(B, -1, -1)

        # Use queries_expanded as "Q", x as "K" and "V".
        # Output shape of attn_out is (B, K, D)
        attn_out, attn_weights = self.attn(
            query=queries_expanded,  # (B, K, D)
            key=x,  # (B, L, D)
            value=x,  # (B, L, D)
        )

        return attn_out  # shape: (B, K, D)