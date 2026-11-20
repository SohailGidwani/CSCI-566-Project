"""Matched fixed-selector and endpoint-selector attention readouts."""
import math

import torch
from torch import nn

from src.models.recurrent import RecurrentTransformer


class QueryReadoutTransformer(RecurrentTransformer):
    def __init__(self, width=128, attention_heads=4, ffn_width=512, dropout=0., arm='constant'):
        if arm not in ('constant', 'query'):
            raise ValueError('Unknown readout arm')
        super().__init__(width, attention_heads, ffn_width, dropout)
        self.arm = arm
        self.selector = nn.Linear(2*width, width, bias=False)

    def pool(self, state, e):
        slots = (96, 99) if self.arm == 'constant' else (97, 98)
        query = self.selector(torch.cat([e[:, i] for i in slots], dim=-1))
        scores = (state*query[:, None]).sum(-1)/math.sqrt(state.shape[-1])
        return (scores.softmax(-1)[:, :, None]*state).sum(1)

    def step(self, state, e, attention_mask=None):
        state = self.block(self.injection_norm(state+self.input_projection(e)), src_mask=attention_mask)
        z = self.readout_norm(self.pool(state, e))
        return state, self.answer_head(z), self.halt_head(torch.cat([z, e[:, -1]], dim=-1)).squeeze(-1)
