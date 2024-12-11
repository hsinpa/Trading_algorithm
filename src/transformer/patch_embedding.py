import torch
import torch.nn as nn

from src.trading_algorithm.evaluation_helper import calculate_num_patches
from src.transformer.positional_encoding import positional_encoding_sin_cos


class PatchEmbedding(nn.Module):
    def __init__(self, batch: int, window_size: int, feature_dim: int, embed_dim: int, patch_size: int, stride: int, padding: int, device: torch.device):
        super().__init__()
        self.batch = batch
        self.feature_dim = feature_dim
        self.patch_size = patch_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.patch_length = calculate_num_patches(window_size, patch_size, stride, padding)

        position_enc = positional_encoding_sin_cos(feature_dim, embed_dim).unsqueeze(0)

        self.proj = nn.Linear(patch_size, embed_dim)
        self.register_buffer("pe", position_enc)

        self.position_ids = torch.arange(self.patch_length, dtype=torch.long, device=device).unsqueeze(0).unsqueeze(0)
        self.learnable_pos_embedding = nn.Embedding(self.patch_length, embed_dim)

        self.layer_norm = nn.LayerNorm(embed_dim, eps=1e-12)
        self.dropout = nn.Dropout()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        position_embeddings = self.learnable_pos_embedding(self.position_ids)

        print('position_embeddings', position_embeddings.shape)

        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)

        print('unfold', x.shape)

        # Linear
        x = self.proj(x)


        # Flat
        # x = x.reshape(self.batch, self.feature_dim, -1)  # Shape: (batch, feature, num_patches * embed_dim)
        # print('Flat', x.shape)


        # Positional encoding
        x = x + position_embeddings

        # x = self.layer_norm(x)
        # x = self.dropout(x)

        print('Patch Embedding', x.shape)

        return x
