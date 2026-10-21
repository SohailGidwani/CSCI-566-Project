import copy
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

import torch
import yaml

from src import train
from src.runtime import LEAD, ROOT, Run, load_config


class ConstantClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([2., 0., 0., 0., 0., 0.]))

    def rollout(self, tokens, cap):
        return self.logits.expand(len(tokens), cap, 6), self.logits.new_zeros(len(tokens), cap)


class PilotTests(unittest.TestCase):
    def evidence_fixture(self, root):
        config = load_config('configs/pilot.yaml')
        config['prerequisites'] = {name: name for name in ['audit', 'overfit', 'mps_smoke', 'calibration']}
        sources = ['src/data/generator.py', 'src/data/operators.py', 'src/data/encode.py', 'src/data/solver.py',
                   'src/models/recurrent.py', 'src/audit.py', 'scripts/calibrate.py']
        hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
        for name in config['prerequisites']:
            folder = root/'runs'/name
            folder.mkdir(parents=True)
            record = dict(status='ok', device='mps', source_files=hashes)
            metrics = dict(gate_passed=True, gate={'passed': True}, label_and_invariance_gate=True,
                           measured_steps=500, width=128, batch_size=32, cap=8,
                           diagnostic='overfit' if name == 'overfit' else 'smoke',
                           conditions={c: {'overfit_gate_passed': True, 'train_accuracy': 1.}
                                       for c in ['parallel', 'sequential']})
            prior_config = copy.deepcopy(config)
            if name == 'overfit':
                prior_config['data']['train_examples'] = 64
            (folder/'run.json').write_text(json.dumps(record))
            (folder/'metrics.json').write_text(json.dumps(metrics))
            (folder/'config.yaml').write_text(yaml.safe_dump(prior_config))
        return config

    def test_validation_checks_do_not_stop_at_perfect_training_accuracy(self):
        tokens = torch.zeros(4, 100, dtype=torch.int64)
        targets = torch.zeros(4, dtype=torch.int64)
        output = io.StringIO()
        with redirect_stdout(output):
            result = train.train_steps(ConstantClassifier(), tokens, targets, 3, 2, 0., cap=2,
                                       check_every=1, validation=(tokens[:3], targets[:3]))
        self.assertIn('minibatch_loss=', output.getvalue())
        self.assertIn('validation_loss=', output.getvalue())
        self.assertEqual(result['steps'], 3)
        self.assertEqual(len(result['checks']), 3)
        for check in result['checks']:
            self.assertEqual(check['validation_accuracy'], 1.)
            self.assertEqual(check['validation_examples'], 3)
            self.assertAlmostEqual(check['validation_loss'], math.log(math.exp(2)+5)-2, places=6)

    def test_real_pilot_rejects_failed_or_stale_prerequisites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.evidence_fixture(root)
            train.validate_pilot(config, root)
            path = root/'runs/audit/metrics.json'
            path.write_text(json.dumps({'gate': {'passed': False}, 'label_and_invariance_gate': True}))
            with self.assertRaisesRegex(ValueError, 'audit'):
                train.validate_pilot(config, root)
            path.write_text(json.dumps({'gate': {'passed': True}, 'label_and_invariance_gate': True}))
            path = root/'runs/audit/run.json'
            record = json.loads(path.read_text())
            record['source_files']['src/data/generator.py'] = 'stale'
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'source'):
                train.validate_pilot(config, root)
            bad = copy.deepcopy(config)
            bad['data']['train_depths'] = [1, 2, 3, 4, 5]
            with self.assertRaisesRegex(ValueError, '1.*4'):
                train.validate_pilot(bad, root)

    def test_ordinary_smoke_cannot_replace_overfit_prerequisite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.evidence_fixture(root)
            config['prerequisites']['overfit'] = config['prerequisites']['mps_smoke']
            with self.assertRaisesRegex(ValueError, 'overfit'):
                train.validate_pilot(config, root)

    def test_changed_solver_or_audit_or_calibrator_requires_fresh_evidence(self):
        from unittest.mock import patch
        original = Path.read_bytes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.evidence_fixture(root)
            for relative in ['src/data/solver.py', 'src/audit.py', 'scripts/calibrate.py']:
                def changed(path):
                    return b'changed prerequisite implementation' if path == ROOT/relative else original(path)
                with self.subTest(source=relative), patch.object(Path, 'read_bytes', changed):
                    with self.assertRaisesRegex(ValueError, 'source'):
                        train.validate_pilot(config, root)

    def test_cpu_pilot_selects_only_id_and_saves_best_and_final_checkpoints(self):
        config = load_config('configs/smoke.yaml')
        config['training'].update(device='cpu', steps=3, check_every=1)
        config['data'].update(train_examples=12, validation_examples=12, train_depths=[1, 2, 3, 4])
        with tempfile.TemporaryDirectory() as tmp:
            with Run(config, 'pilot regression', LEAD, 'unittest', root=tmp) as run:
                train.run_training(config, run, LEAD, task='pilot')
                for condition in config['conditions']:
                    result = run.metrics['conditions'][condition]
                    self.assertEqual(result['steps'], 3)
                    self.assertEqual(len(result['progress']), 3)
                    self.assertTrue(all(c['validation_examples'] == 8 for c in result['progress']))
                    self.assertEqual(result['selection']['depths'], [1, 2, 3, 4])
                    self.assertEqual(result['validation_id']['examples'], 8)
                    self.assertEqual(result['validation_pseudo_ood']['examples'], 4)
                    self.assertEqual(len(result['validation_id']['accuracy_by_loop']), 16)
                    best = torch.load(run.path/'checkpoints'/f'{condition}.pt', map_location='cpu', weights_only=True)
                    last = torch.load(run.path/'checkpoints'/f'{condition}-last.pt', map_location='cpu', weights_only=True)
                    self.assertEqual(last['steps'], 3)
                    self.assertEqual(best['steps'], min(result['progress'], key=lambda c: c['validation_loss'])['step'])
                    self.assertNotIn('optimizer', best)
                    self.assertIn('optimizer', last)
                    self.assertEqual(best['selection_depths'], [1, 2, 3, 4])
                    trace = torch.load(run.path/'traces'/f'{condition}-validation.pt', map_location='cpu', weights_only=True)
                    self.assertEqual(tuple(trace['logits'].shape), (12, 16, 6))
                    self.assertEqual(tuple(trace['raw_halt_logits'].shape), (12, 16))
                    self.assertTrue(torch.isfinite(trace['raw_halt_logits']).all())
                    self.assertEqual(trace['checkpoint_id'], result['checkpoint_id'])
