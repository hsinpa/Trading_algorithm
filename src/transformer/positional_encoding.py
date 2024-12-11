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