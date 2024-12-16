import torch
import torch.nn as nn
from src.transformer.transformer_component import TransformerConfig


class PatchEmbedding(nn.Module):
    def __init__(self,  config: TransformerConfig):
        super().__init__()
        self.batch = config.batch_size
        self.patch_size = config.patch_size
        self.stride = config.patch_stride
        self.embed_dim = config.embed_dim
        self.patch_length = config.patch_length
        self.padding_patch_layer = nn.ReplicationPad1d((0, config.patch_padding))

        self.proj = nn.Linear(self.patch_size, self.embed_dim)

        self.position_ids = torch.arange(self.patch_length, dtype=torch.int, device=config.device).unsqueeze(0).unsqueeze(0)

        self.learnable_pos_embedding = nn.Embedding(config.patch_length, self.embed_dim)

        self.layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-12)
        self.dropout = nn.Dropout()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        position_embeddings = self.learnable_pos_embedding(self.position_ids)
        # print('position_embeddings', position_embeddings.shape)

        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)

        # Input embedding
        x = self.proj(x)
        # print('unfold', x)

        # Positional encoding
        x = x + position_embeddings

        B, F, P, PE = x.shape
        x = x.view(B, F * P, PE)

        x = self.layer_norm(x)
        x = self.dropout(x)

       #  print('Patch Embedding', x.shape)

        return x
