"""Tiny CPU smoke for the visible-only binding probe; no MPS."""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.probe_binding import (
    assert_direct_edge_gate, probe_binding, query_edge_label, query_edge_one_hot,
)
from src.data.generator import make_dataset
from src.runtime import Run, load_config


class ProbeBindingTests(unittest.TestCase):
    def test_direct_edge_gate_and_finite_probe_metrics(self):
        cfg = load_config('configs/retrieval_smoke.yaml')
        cfg['data'].update(train_examples=12, validation_examples=12)
        with tempfile.TemporaryDirectory() as tmp:
            with Run(cfg, 'binding probe CI', 'CI smoke', 'unittest',
                     root=Path(tmp), member='CI smoke') as run:
                result = probe_binding(cfg, run)
            self.assertTrue(result['direct_edge_gate']['passed'])
            self.assertEqual(result['direct_edge_gate']['targets_checked'], 96)
            self.assertEqual(result['kind'], 'descriptive_visible_probe')
            self.assertIn('not leakage-gate', result['interpretation'].lower())
            self.assertAlmostEqual(result['chance'], 1 / 6)
            counts = result['constant_baseline']['training_counts']
            self.assertEqual(result['constant_baseline']['class'], int(np.argmax(counts)))
            for family in ['surface', 'shuffled_label']:
                for name in ['logistic', 'forest']:
                    metrics = result['probes'][family][name]
                    self.assertTrue(0.0 <= metrics['accuracy'] <= 1.0)
                    for key in ['accuracy', 'vs_chance', 'vs_constant_baseline']:
                        self.assertTrue(math.isfinite(metrics[key]))
            self.assertEqual(result['probes']['positive_control']['deterministic_argmax']['accuracy'], 1.0)
            self.assertGreaterEqual(result['probes']['positive_control']['logistic']['accuracy'], 0.9)
            self.assertGreaterEqual(
                result['probes']['positive_control']['deterministic_argmax']['accuracy'],
                result['probes']['surface']['logistic']['accuracy'])
            run_dir = Path(tmp) / 'runs' / run.run_id
            self.assertTrue((run_dir / 'binding_probe.json').is_file())
            self.assertTrue((run_dir / 'metrics.json').is_file())
            self.assertTrue((run_dir / 'run.json').is_file())
            self.assertTrue((run_dir / 'environment.json').is_file())
            self.assertTrue((run_dir / 'config.yaml').is_file())
            self.assertTrue((Path(tmp) / 'notes' / 'runs' / f'{run.run_id}.md').is_file())
            record = json.loads((run_dir / 'run.json').read_text())
            self.assertEqual(record['status'], 'ok')
            self.assertIn('wall_seconds', record)
            metrics = json.loads((run_dir / 'metrics.json').read_text())
            self.assertEqual(metrics['kind'], 'descriptive_visible_probe')

    def test_query_edge_label_matches_depth_one_target(self):
        pair = make_dataset(1, [1], 566, 'train')[0]
        label = query_edge_label(pair['parallel']['visible'])
        self.assertTrue(all(rec['target'] == label for rec in pair.values()))
        self.assertEqual(assert_direct_edge_gate([pair]), len(pair))
        one_hot = query_edge_one_hot(pair['parallel']['visible'])
        self.assertEqual(int(one_hot.argmax()), label)

    def test_gate_raises_on_corrupted_target(self):
        pair = make_dataset(1, [1], 566, 'train')[0]
        bad = copy.deepcopy(pair)
        bad['parallel']['target'] = (bad['parallel']['target'] + 1) % 6
        with self.assertRaisesRegex(AssertionError, 'Direct query-edge gate failed'):
            assert_direct_edge_gate([bad])

    def test_rejects_non_depth_one_config(self):
        cfg = load_config('configs/smoke.yaml')
        with tempfile.TemporaryDirectory() as tmp:
            with Run(cfg, 'binding probe reject', 'CI smoke', 'unittest',
                     root=Path(tmp), member='CI smoke') as run:
                with self.assertRaisesRegex(ValueError, 'depth-1'):
                    probe_binding(cfg, run)

    def test_failed_probe_still_writes_run_record(self):
        cfg = load_config('configs/retrieval_smoke.yaml')
        cfg['data'].update(train_examples=12, validation_examples=12)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                with Run(cfg, 'binding probe fail', 'CI smoke', 'unittest',
                         root=Path(tmp), run_id='probe-fail', member='CI smoke') as run:
                    with mock.patch('scripts.probe_binding._probe_set',
                                    side_effect=RuntimeError('forced probe failure')):
                        probe_binding(cfg, run)
            run_dir = Path(tmp) / 'runs' / 'probe-fail'
            record = json.loads((run_dir / 'run.json').read_text())
            self.assertEqual(record['status'], 'failed')
            self.assertIn('RuntimeError', record.get('error', ''))
            self.assertTrue((run_dir / 'error.txt').is_file())


if __name__ == '__main__':
    unittest.main()
