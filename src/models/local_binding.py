"""Matched pointwise and local-edge encoders over the unchanged atomic input."""
import torch
from torch import nn

from src.models.recurrent import RecurrentTransformer

ARMS = ('pointwise', 'edge')


class LocalBindingTransformer(RecurrentTransformer):
    def __init__(self, width=128, attention_heads=4, ffn_width=512, dropout=0.0, arm='pointwise'):
        if arm not in ARMS:
            raise ValueError(f'Unknown input encoder arm: {arm}')
        super().__init__(width, attention_heads, ffn_width, dropout)
        self.arm = arm
        self.local_encoder = nn.Sequential(nn.Linear(3*width, width), nn.GELU(), nn.Linear(width, width))
        indices = torch.arange(100)[:, None].expand(-1, 3).clone()
        if arm == 'edge':
            indices[:96] = torch.arange(96).reshape(32, 3).repeat_interleave(3, dim=0)
            indices[96:99] = torch.tensor([97, 96, 98])
        # The arm determines this grammar buffer; it is not a trainable checkpoint parameter.
        self.register_buffer('context_indices', indices, persistent=False)

    def encode(self, tokens):
        base = super().encode(tokens)
        embeddings = self.token_embedding(tokens)
        context = embeddings[:, self.context_indices].flatten(-2)
        return base + self.local_encoder(context)
