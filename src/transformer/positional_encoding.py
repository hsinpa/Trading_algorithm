import math

import torch
from torch import nn



def positional_encoding(seq_len: int, embedding_dim: int):
    position_index = torch.arange(seq_len).unsqueeze(1)

    # this part is static, so calculate once here
    # half size of embedding_dim
    div_term = torch.arange(0, embedding_dim, 2) * (-math.log(10000.0) / embedding_dim)
    div_term = torch.exp(div_term)

    pe = torch.zeros(seq_len, embedding_dim)

    # {target_index}::{skip} => For our case, skip 2 index in a loop
    pe[:, 0::2] = torch.sin(position_index * div_term)
    pe[:, 1::2] = torch.cos(position_index * div_term)

    return pe

def positional_encoding_sin_cos(seq_len: int, embedding_dim: int):
    # Create position indices for the P dimension
    position_index = torch.arange(seq_len).unsqueeze(1).float()  # Shape (P, 1)

    # Compute the div_term for the embedding dimensions
    div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))  # Shape (V/2,)

    # Initialize the positional encoding tensor
    pe = torch.zeros(seq_len, embedding_dim)

    # Apply sin to even indices and cos to odd indices
    pe[:, 0::2] = torch.sin(position_index * div_term)  # Even indices
    pe[:, 1::2] = torch.cos(position_index * div_term)  # Odd indices

    return pe


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()
        # Create a parameter of shape (max_len, d_model)
        self.weight = nn.Parameter(torch.randn(max_len, d_model))
        self.max_len = max_len
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: A tensor of shape (batch_size, seq_len),
               typically the indices of your sequence tokens or their embeddings.
               The length of this dimension (seq_len) is used to slice positional embeddings.

        Returns:
            A tensor of shape (batch_size, seq_len, d_model) containing the positional embeddings.
        """
        seq_len = x.size(1)
        # Ensure we don't exceed the max_len
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum length {self.max_len}.")

        # Indices for each position: [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=x.device, dtype=torch.long)

        # Retrieve embeddings for these positions
        pos_emb = self.weight[positions]  # shape: (seq_len, d_model)

        # Broadcast to (batch_size, seq_len, d_model)
        pos_emb = pos_emb.unsqueeze(0).expand(x.size(0), seq_len, self.d_model)
        return pos_emb
