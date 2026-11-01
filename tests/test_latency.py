import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from scripts.latency import benchmark_latency as script_benchmark_latency, run_latency
from scripts.run_queue import run_pending
from src.evaluate import benchmark_latency
from src.models.recurrent import RecurrentTransformer
from src.runtime import load_config


class LatencyTests(unittest.TestCase):
    def test_public_evaluate_benchmark_latency_cpu_regression(self):
        model = RecurrentTransformer(8, 2, 16, 0.0).eval()
        tokens = torch.zeros((1, 100), dtype=torch.int64)
        result = benchmark_latency(model, tokens, policy='fixed', cap=1, warmup=1, repeats=3)
        self.assertIs(script_benchmark_latency, benchmark_latency)
        self.assertEqual(result['batch_size'], 1)
        self.assertEqual(result['cap'], 1)
        self.assertGreater(result['latency_ms_p50'], 0)
        self.assertGreaterEqual(result['latency_ms_p95'], result['latency_ms_p50'])
        self.assertGreater(result['examples_per_second'], 0)

    def test_cpu_smoke_runs_through_the_yaml_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'queue').mkdir()
            (root/'queue/018-latency-smoke.yaml').write_text(
                'config: configs/latency_smoke.yaml\n'
                'purpose: bounded latency smoke\n'
                'owner: Tyler Davis\n'
                'expected_wall_time: 1 minute\n'
                'task: latency\n')
            result = run_pending(root, 'Tyler Davis', limit=1)
            self.assertEqual(result, {'done': 1, 'failed': 0})
            self.assertTrue((root/'queue/done/018-latency-smoke.yaml').exists())
            record_path = next((root/'runs').glob('*/run.json'))
            record = json.loads(record_path.read_text())
            metrics = json.loads(record_path.with_name('metrics.json').read_text())
            self.assertEqual(record['status'], 'ok')
            self.assertEqual(metrics['diagnostic'], 'inference_latency')
            self.assertEqual(metrics['optimizer_steps'], 0)
            self.assertIn('cap_2_batch_1', metrics['measurements'])
            self.assertIn('cap_2_batch_2', metrics['measurements'])

    def test_real_latency_enforces_verified_training_machine(self):
        config = load_config('configs/latency.yaml')
        with patch('scripts.latency.require_training_machine', side_effect=PermissionError('guard')) as guard:
            with self.assertRaisesRegex(PermissionError, 'guard'):
                run_latency(config, None, 'Tyler Davis')
            guard.assert_called_once_with('Tyler Davis')

    def test_smoke_latency_limits_reject_unbounded_settings(self):
        config = load_config('configs/latency_smoke.yaml')
        config['latency']['repeats'] = 6
        with self.assertRaisesRegex(ValueError, 'Smoke latency limits'):
            run_latency(config, None, 'Tyler Davis')
