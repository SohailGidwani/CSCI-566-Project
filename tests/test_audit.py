import copy
import tempfile
from pathlib import Path
import unittest
import numpy as np

from src.audit import input_features, classifier_report, run_audit
from src.data.generator import generate
from src.runtime import Run, load_config


class AuditTests(unittest.TestCase):
    def test_surface_features_accept_visible_only(self):
        rec = generate(3, 566, 'train')['parallel']
        x = input_features(rec['visible'])
        self.assertEqual(x.ndim, 1)
        self.assertTrue(np.isfinite(x).all())
        bad = dict(rec['visible'], depth=3)
        with self.assertRaises(ValueError):
            input_features(bad)
        altered = copy.deepcopy(rec)
        altered['audit']['depth'] = 1000
        self.assertTrue(np.array_equal(x, input_features(altered['visible'])))

    def test_oracle_control_and_refitted_permutation_null(self):
        y = np.tile(np.arange(1, 7), 15)
        x = (32-y).reshape(-1, 1)
        r = classifier_report(x, y, x, y, np.arange(len(y)), seed=566,
                              bootstrap_samples=40, permutations=9, model_name='logistic')
        self.assertEqual(r['accuracy'], 1)
        self.assertEqual(r['bootstrap_95'], [1, 1])
        self.assertLessEqual(r['permutation_p'], 0.1)
        self.assertLess(r['shuffled_label_accuracy'], 0.4)
        self.assertEqual(len(r['permutation_null']), 9)

    def test_low_resolution_smoke_audit_cannot_clear_training_gate(self):
        cfg = load_config('configs/smoke.yaml')
        cfg['audit'].update(examples_per_split=60, bootstrap_samples=10, permutations=1)
        with tempfile.TemporaryDirectory() as tmp:
            with Run(cfg, 'audit test', 'CI smoke', 'unittest', root=Path(tmp), member='CI smoke') as run:
                result = run_audit(cfg, run)
                self.assertEqual(result['oracle_distractor_count']['accuracy'], 1)
                self.assertFalse(result['gate']['passed'])
                self.assertEqual(result['gate']['status'], 'inconclusive_smoke')
