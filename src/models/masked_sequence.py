"""Original parameter layout with padding keys excluded at every recurrence."""
import torch
from src.models.recurrent import RecurrentTransformer


class MaskedSequenceTransformer(RecurrentTransformer):
    def encode(self, tokens):
        e = super().encode(tokens)
        positions = torch.arange(100, device=tokens.device)[None, :]
        eos = tokens.eq(6)
        end = eos.long().argmax(1)[:, None]
        valid = ((positions < end) & (tokens < 6)
                 | (positions == end) & eos
                 | (positions > end) & (positions < 99) & tokens.eq(7)
                 | (positions == 99) & tokens.eq(8))
        if (not bool((eos.sum(1) == 1).all()) or not bool(((end >= 1) & (end <= 6)).all())
                or not bool(valid.all())):
            raise ValueError('Expected canonical auxiliary relation/EOS/PAD/READ sequence of length1..6')
        return e

    def step_with_mask(self, state, e, pad_mask):
        if (pad_mask.dtype != torch.bool or pad_mask.shape != e.shape[:2]
                or bool(pad_mask.all(1).any())):
            raise ValueError('Expected per-row boolean padding mask with an active token')
        state = self.block(self.injection_norm(state + self.input_projection(e)),
                           src_key_padding_mask=pad_mask)
        z = self.readout_norm(state[:, -1])
        return state, self.answer_head(z), self.halt_head(torch.cat([z, e[:, -1]], dim=-1)).squeeze(-1)

    def rollout(self, tokens, max_steps, force_all=True):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        if not force_all:
            raise NotImplementedError('Rollout always records the full trace')
        e = self.encode(tokens)
        pad_mask = tokens.eq(7)
        state = torch.zeros_like(e)
        answers, hazards = [], []
        for _ in range(max_steps):
            state, logits, halt_logit = self.step_with_mask(state, e, pad_mask)
            answers.append(logits)
            hazards.append(halt_logit)
        return torch.stack(answers, dim=1), torch.stack(hazards, dim=1)
