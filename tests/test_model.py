import inspect
import unittest
import torch

from src.data.generator import generate
from src.data.encode import encode
from src.models.recurrent import RecurrentTransformer
from src.train import train_steps


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(566)
        self.model = RecurrentTransformer(width=32, attention_heads=4, ffn_width=128)
        tokens = encode(generate(2, 566, 'train')['parallel']['visible'])
        self.tokens = torch.tensor([tokens, tokens], dtype=torch.int64)

    def test_shared_parameter_count_shapes_raw_halt_and_gradients(self):
        params = sum(p.numel() for p in self.model.parameters())
        logits, halt = self.model.rollout(self.tokens, 3)
        self.assertEqual(tuple(logits.shape), (2, 3, 6))
        self.assertEqual(tuple(halt.shape), (2, 3))
        loss = logits.square().mean()+halt.square().mean()
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))
        self.assertIsNotNone(self.model.halt_head[-1].weight.grad)
        self.model.rollout(self.tokens, 16)
        self.assertEqual(params, sum(p.numel() for p in self.model.parameters()))
        self.assertEqual(sum(isinstance(m, torch.nn.TransformerEncoderLayer) for m in self.model.modules()), 1)
        self.assertEqual(list(inspect.signature(self.model.step).parameters), ['state', 'e', 'attention_mask'])

    def test_fixed_inference_matches_trace_and_calls_only_cap_steps(self):
        self.model.eval()
        with torch.no_grad():
            trace, raw = self.model.rollout(self.tokens, 16)
            calls = []
            hook = self.model.block.register_forward_hook(lambda *args: calls.append(1))
            prediction, steps, cap_hit = self.model.infer(self.tokens, 'fixed', 2)
            hook.remove()
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(prediction, trace[:, 1].argmax(-1)))
        self.assertTrue(torch.equal(steps, torch.tensor([2, 2])))
        self.assertTrue(cap_hit.all())
        # Grad-enabled and inference fast paths can differ at floating-point rounding.
        torch.testing.assert_close(raw[:, -1], self.model.rollout(self.tokens, 16)[1][:, -1], rtol=1e-5, atol=1e-6)

    def test_training_loop_is_finite_and_uses_final_step_ce(self):
        labels = torch.tensor([0, 0])
        before = self.model.answer_head.weight.detach().clone()
        result = train_steps(self.model, self.tokens, labels, steps=3, batch_size=2,
                             learning_rate=.003, cap=2, fixed_horizon=None, seed=566)
        self.assertEqual(result['steps'], 3)
        self.assertEqual(len(result['loss_history']), 3)
        self.assertTrue(all(1 <= t <= 2 for t in result['horizon_history']))
        self.assertFalse(torch.equal(before, self.model.answer_head.weight))

    def test_metadata_and_malformed_tokens_rejected(self):
        for bad in [{'tokens': self.tokens, 'depth': 2}, self.tokens.float(), self.tokens[:, :99]]:
            with self.assertRaises((ValueError, TypeError)):
                self.model.encode(bad)
        with self.assertRaises(ValueError):
            self.model.rollout(self.tokens, 0)
        self.model.eval()
        with self.assertRaises(NotImplementedError):
            self.model.infer(self.tokens, 'learned', 8)

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS unavailable; CPU required and tested')
    def test_mps_smoke_finite(self):
        self.model.to('mps')
        logits, halt = self.model.rollout(self.tokens.to('mps'), 2)
        loss = logits.square().mean()+halt.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
