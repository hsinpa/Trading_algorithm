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

        self.position_ids = torch.arange(self.patch_length, device=config.device).unsqueeze(0).expand(self.batch, -1)
        self.feature_ids = torch.arange(config.seq_len, device=config.device).unsqueeze(0).expand(self.batch, -1)

        self.learnable_pos_embedding = nn.Embedding(config.patch_length, self.embed_dim)
        self.feature_embedding = nn.Embedding(config.seq_len, self.embed_dim)

        self.layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-12)
        self.dropout = nn.Dropout()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        position_embeddings = self.learnable_pos_embedding(self.position_ids)
        feature_embed = self.feature_embedding(self.feature_ids)

        # print('position_embeddings', position_embeddings.shape)

        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)

        # Input embedding
        x = self.proj(x)
        # print('unfold', x.shape)

        feature_embed = feature_embed.unsqueeze(2)  # (batch, num_features, 1, embed_dim)
        position_embeddings = position_embeddings.unsqueeze(1)      # (batch, 1, num_patches, embed_dim)

        # print('feature_embed', feature_embed.shape)
        # print('position_embeddings', position_embeddings.shape)

        # Positional encoding
        x = x + position_embeddings + feature_embed

        B, F, P, PE = x.shape
        x = x.view(B, F * P, PE)

        x = self.layer_norm(x)
        x = self.dropout(x)

       #  print('Patch Embedding', x.shape)

        return x
