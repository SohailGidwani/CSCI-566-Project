import importlib
import importlib.util
import unittest

import torch

from src.models.recurrent import RecurrentTransformer


class LocalBindingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.assertIsNotNone(importlib.util.find_spec('src.models.local_binding'), 'local binding model not implemented')
        self.cls = importlib.import_module('src.models.local_binding').LocalBindingTransformer

    def test_manual_edge_and_query_context_preserves_original_slots(self):
        model = self.cls(8, 2, 16, 0.0, arm='edge')
        self.assertEqual(model.context_indices[0].tolist(), [0, 1, 2])
        self.assertEqual(model.context_indices[5].tolist(), [3, 4, 5])
        self.assertEqual(model.context_indices[95].tolist(), [93, 94, 95])
        self.assertEqual(model.context_indices[96:99].tolist(), [[97, 96, 98]] * 3)
        self.assertEqual(model.context_indices[99].tolist(), [99, 99, 99])
        control = self.cls(8, 2, 16, 0.0, arm='pointwise')
        self.assertEqual(control.context_indices[97].tolist(), [97, 97, 97])
        tokens = torch.arange(100).remainder(32)[None]
        seen = []
        hook = model.local_encoder[0].register_forward_pre_hook(lambda _, args: seen.append(args[0].detach()))
        result = model.encode(tokens)
        hook.remove()
        embeddings = model.token_embedding(tokens)
        self.assertEqual(tuple(seen[0].shape), (1, 100, 24))
        torch.testing.assert_close(seen[0][0, 0], embeddings[0, :3].reshape(-1))
        torch.testing.assert_close(seen[0][0, 97], embeddings[0, [97, 96, 98]].reshape(-1))
        expected = embeddings + model.position_embedding(torch.arange(100)) + model.local_encoder(seen[0])
        torch.testing.assert_close(result, expected)

    def test_arms_have_identical_trainable_initialization_and_shared_recurrence(self):
        torch.manual_seed(566)
        control = self.cls(16, 4, 64, 0.0, arm='pointwise')
        torch.manual_seed(566)
        edge = self.cls(16, 4, 64, 0.0, arm='edge')
        self.assertEqual(dict(control.named_parameters()).keys(), dict(edge.named_parameters()).keys())
        for name, parameter in control.named_parameters():
            self.assertTrue(torch.equal(parameter, dict(edge.named_parameters())[name]), name)
        count = sum(p.numel() for p in edge.parameters())
        logits, raw = edge.rollout(torch.zeros(2, 100, dtype=torch.int64), 16)
        self.assertEqual(tuple(logits.shape), (2, 16, 6))
        self.assertEqual(tuple(raw.shape), (2, 16))
        (logits.square().mean() + raw.square().mean()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in edge.parameters() if p.grad is not None))
        self.assertIsNotNone(edge.local_encoder[0].weight.grad)
        self.assertEqual(sum(p.numel() for p in edge.parameters()), count)
        self.assertEqual(sum(isinstance(m, torch.nn.TransformerEncoderLayer) for m in edge.modules()), 1)
        self.assertEqual(sum(p.numel() for p in control.parameters()), count)

    def test_invalid_inputs_and_arm_are_rejected_without_changing_legacy_model(self):
        with self.assertRaises(ValueError):
            self.cls(8, 2, 16, arm='other')
        model = self.cls(8, 2, 16)
        for bad in [{'depth': 1}, torch.zeros(1, 99, dtype=torch.int64), torch.zeros(1, 100)]:
            with self.assertRaises((ValueError, TypeError)):
                model.encode(bad)
        legacy = RecurrentTransformer(8, 2, 16)
        self.assertFalse(hasattr(legacy, 'local_encoder'))

    def test_cached_trace_summary_matches_public_evaluator(self):
        from src import evaluate
        self.assertTrue(hasattr(evaluate, 'forced_metrics_from_trace'), 'cached trace summarizer not implemented')
        trace = torch.zeros(2, 2, 6)
        trace[0, 0, 0] = trace[0, 1, 1] = trace[1, 0, 0] = trace[1, 1, 1] = 3
        targets, depths = torch.tensor([0, 1]), torch.tensor([1, 1])
        class Cached(torch.nn.Module):
            def rollout(self, tokens, cap):
                return trace[:len(tokens), :cap], torch.zeros(len(tokens), cap)
        expected = evaluate.forced_metrics(Cached().eval(), torch.zeros(2, 100, dtype=torch.int64), targets, depths, cap=2)
        self.assertEqual(evaluate.forced_metrics_from_trace(trace, targets, depths), expected)
        self.assertEqual(expected['accuracy_by_loop'], [0.5, 0.5])
        self.assertEqual(expected['ever_correct_then_wrong_fraction'], 0.5)
        with self.assertRaises(ValueError):
            evaluate.forced_metrics_from_trace(trace, targets, torch.tensor([1, 7]))
