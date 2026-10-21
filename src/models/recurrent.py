"""One shared pre-norm layer, pointwise input encoding, no recurrence index."""
import torch
from torch import nn


class RecurrentTransformer(nn.Module):
    def __init__(self, width=128, attention_heads=4, ffn_width=512, dropout=0.0):
        super().__init__()
        self.token_embedding = nn.Embedding(32, width)
        self.position_embedding = nn.Embedding(100, width)
        self.input_projection = nn.Linear(width, width, bias=False)
        self.injection_norm = nn.LayerNorm(width)
        self.block = nn.TransformerEncoderLayer(width, attention_heads, ffn_width, dropout,
                                                activation='gelu', batch_first=True, norm_first=True)
        self.readout_norm = nn.LayerNorm(width)
        self.answer_head = nn.Linear(width, 6)
        self.halt_head = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, 1))

    def encode(self, tokens):
        if not isinstance(tokens, torch.Tensor):
            raise TypeError('Model accepts token tensors only, never audit records')
        if tokens.dtype != torch.int64 or tokens.ndim != 2 or tokens.shape[1] != 100:
            raise ValueError('Expected int64 tokens [batch,100]')
        if not tokens.numel() or bool(((tokens < 0) | (tokens >= 32)).any()):
            raise ValueError('Nonempty atomic IDs must be in 0..31')
        return self.token_embedding(tokens)+self.position_embedding(torch.arange(100, device=tokens.device))

    def step(self, state, e, attention_mask=None):
        state = self.block(self.injection_norm(state+self.input_projection(e)), src_mask=attention_mask)
        z = self.readout_norm(state[:, -1])
        return state, self.answer_head(z), self.halt_head(torch.cat([z, e[:, -1]], dim=-1)).squeeze(-1)

    def rollout(self, tokens, max_steps, force_all=True):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        if not force_all:
            raise NotImplementedError('Use infer for online policies; rollout always records the full trace')
        e = self.encode(tokens)
        state = torch.zeros_like(e)
        answers, hazards = [], []
        for _ in range(max_steps):
            state, logits, halt_logit = self.step(state, e)
            answers.append(logits); hazards.append(halt_logit)
        return torch.stack(answers, dim=1), torch.stack(hazards, dim=1)

    def forward(self, tokens, max_steps=8):
        return self.rollout(tokens, max_steps)

    @torch.no_grad()
    def infer(self, tokens, policy, cap):
        if self.training:
            raise ValueError('Call eval() before inference')
        if policy != 'fixed':
            raise NotImplementedError('Confidence and learned exits follow the halting-math gate')
        logits, _ = self.rollout(tokens, cap)
        steps = torch.full((len(tokens),), cap, dtype=torch.int64, device=tokens.device)
        return logits[:, -1].argmax(-1), steps, torch.ones_like(steps, dtype=torch.bool)
