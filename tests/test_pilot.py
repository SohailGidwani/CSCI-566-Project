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

    def test_retrieval_keeps_pilot_depth_guard_and_shared_evidence_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.evidence_fixture(root)
            config['stage'] = 'retrieval'
            config['conditions'] = ['parallel']
            config['data'].update(train_depths=[1], validation_depths=[1])
            train.validate_retrieval(config, root)
            with self.assertRaisesRegex(ValueError, '1.*4'):
                train.validate_pilot(config, root)
            for section, key, value in [('data', 'train_depths', [1, 2]),
                                        ('data', 'validation_depths', [1, 5]),
                                        ('conditions', None, ['parallel', 'sequential']),
                                        ('training', 'fixed_horizon', 8),
                                        ('training', 'check_every', 0)]:
                bad = copy.deepcopy(config)
                if key is None:
                    bad[section] = value
                else:
                    bad[section][key] = value
                with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                    train.validate_retrieval(bad, root)
            bad = copy.deepcopy(config)
            bad.pop('prerequisites')
            with self.assertRaisesRegex(ValueError, 'prerequisite|requires'):
                train.validate_retrieval(bad, root)
            path = root/'runs/audit/metrics.json'
            path.write_text(json.dumps({'gate': {'passed': False}, 'label_and_invariance_gate': True}))
            with self.assertRaisesRegex(ValueError, 'audit'):
                train.validate_retrieval(config, root)
            path.write_text(json.dumps({'gate': {'passed': True}, 'label_and_invariance_gate': True}))
            path = root/'runs/calibration/run.json'
            record = json.loads(path.read_text())
            record['source_files']['src/models/recurrent.py'] = 'stale'
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'source'):
                train.validate_retrieval(config, root)

    def test_retrieval_queue_cpu_path_preserves_targets_and_checkpoint_roles(self):
        from collections import Counter
        from scripts.run_queue import run_pending
        from src.data.encode import decode
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'queue').mkdir()
            (root/'queue/retrieval.yaml').write_text(yaml.safe_dump(dict(
                config='configs/retrieval_smoke.yaml', purpose='depth-one regression', owner='Tyler Davis',
                expected_wall_time='2 minutes', task='retrieval')))
            with redirect_stdout(io.StringIO()):
                totals = run_pending(root, 'Tyler Davis', limit=1)
            self.assertEqual(totals, {'done': 1, 'failed': 0})
            folder, = (root/'runs').iterdir()
            meta = json.loads((folder/'run.json').read_text())
            metrics = json.loads((folder/'metrics.json').read_text())
            self.assertEqual(meta['status'], 'ok')
            self.assertEqual(metrics['diagnostic'], 'retrieval')
            self.assertEqual(set(metrics['conditions']), {'parallel'})
            info = metrics['conditions']['parallel']
            self.assertEqual(info['steps'], 24)
            self.assertEqual(info['selection']['depths'], [1])
            self.assertEqual(info['validation_id']['examples'], 24)
            self.assertIsNone(info['validation_pseudo_ood'])
            trace = torch.load(folder/'traces/parallel-validation.pt', map_location='cpu', weights_only=True)
            self.assertEqual(tuple(trace['logits'].shape), (24, 16, 6))
            self.assertEqual(tuple(trace['raw_halt_logits'].shape), (24, 16))
            for tokens, target in zip(trace['tokens'].tolist(), trace['targets'].tolist()):
                visible = decode(tokens)
                query = visible['query']
                labels = [label for source, label, dest in visible['edges']
                          if source == query['source'] and dest == query['target']]
                self.assertEqual(labels, [target])
            records = [json.loads(line) for line in (folder/'manifest.jsonl').read_text().splitlines()]
            self.assertEqual({r['depth'] for r in records}, {1})
            self.assertEqual(len(records), (64+24)*4)
            answers = {}
            for record in records:
                answers.setdefault(record['example_id'], set()).add(record['answer'])
            self.assertTrue(all(len(labels) == 1 for labels in answers.values()))
            counts = Counter(r['answer'] for r in records if r['split'] == 'train' and r['condition'] == 'parallel')
            majority = min(counts, key=lambda value: (-counts[value], value))
            self.assertEqual(info['constant_baseline']['class'], majority)
            expected = sum(t == majority for t in trace['targets'].tolist())/24
            self.assertAlmostEqual(info['constant_baseline']['id_accuracy'], expected, places=6)
            best = torch.load(folder/'checkpoints/parallel.pt', map_location='cpu', weights_only=True)
            last = torch.load(folder/'checkpoints/parallel-last.pt', map_location='cpu', weights_only=True)
            self.assertEqual(best['steps'], info['selection']['best_step'])
            self.assertEqual(last['steps'], 24)
            self.assertIn('optimizer', last)
            self.assertNotIn('optimizer', best)
            self.assertTrue(0 <= info['final_checkpoint_train_accuracy'] <= 1)
            self.assertEqual(info['final_checkpoint_validation_accuracy'], info['progress'][-1]['validation_accuracy'])
            self.assertTrue(metrics['execution_passed'])
            self.assertFalse(info['convergence_established'])

    def test_retrieval_cannot_use_smoke_to_bypass_compute_limits(self):
        config = load_config('configs/retrieval_smoke.yaml')
        config['training']['steps'] = 33
        with self.assertRaisesRegex(ValueError, 'Smoke'):
            train.run_training(config, None, 'Tyler Davis', task='retrieval')
        config = load_config('configs/retrieval.yaml')
        with self.assertRaises(PermissionError):
            train.run_training(config, None, 'Tyler Davis', task='retrieval')

    def test_arithmetic_requires_one_add_or_sub_condition_and_matching_pilot_depths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.evidence_fixture(root)
            config['stage'] = 'arithmetic'
            config['conditions'] = ['add']
            train.validate_arithmetic(config, root)
            config['conditions'] = ['sub']
            train.validate_arithmetic(config, root)
            for mutation in (
                lambda c: c.update(conditions=['add', 'sub']),
                lambda c: c.update(conditions=['parallel']),
                lambda c: c.update(stage='pilot'),
                lambda c: c['data'].update(train_depths=[1, 2, 3, 4, 5]),
                lambda c: c['data'].update(validation_depths=[1, 2, 3, 4]),
                lambda c: c['training'].update(fixed_horizon=8),
                lambda c: c['training'].update(check_every=0),
            ):
                bad = copy.deepcopy(config)
                mutation(bad)
                with self.subTest(config=bad), self.assertRaises(ValueError):
                    train.validate_arithmetic(bad, root)

    def test_arithmetic_queue_request_is_accepted_without_starting_training(self):
        from scripts.run_queue import run_pending
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'queue').mkdir()
            (root/'queue/arithmetic.yaml').write_text(yaml.safe_dump(dict(
                config='configs/arithmetic_add.yaml', purpose='queue dispatch regression', owner='Tyler Davis',
                expected_wall_time='test only', task='arithmetic')))
            dispatched = []
            totals = run_pending(root, 'Tyler Davis', limit=1,
                                 execute=lambda task, config, run, member: dispatched.append((task, config['stage'], config['conditions'])))
            self.assertEqual(totals, {'done': 1, 'failed': 0})
            self.assertEqual(dispatched, [('arithmetic', 'arithmetic', ['add'])])
