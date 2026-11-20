import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from src.runtime import ROOT, LEAD, Run, load_config
from src.data.encode import decode
from src.data.generator import group_id, partition
from src.data.operators import TABLES
from src.data.solver import solve


def small_config():
    cfg = load_config(ROOT/'configs/smoke.yaml')
    cfg['data'].update(train_examples=8, validation_examples=4)
    cfg['training'].update(steps=2, batch_size=4, device='cpu')
    cfg['multi_query'] = dict(phase='smoke', acceptance_examples=4)
    return cfg


class MultiQueryTests(unittest.TestCase):
    def test_pairs_have_different_answers_shared_graph_and_family_safe_splits(self):
        from src.multi_query import validate_config, build_bank
        cfg = validate_config(small_config(), LEAD)
        bank = build_bank(cfg, ROOT)
        groups = set()
        for pool, data in bank['pools'].items():
            x, y = data['tokens'], data['targets']
            self.assertEqual(x.shape[1:], (2, 100))
            self.assertTrue(torch.equal(x[:, 0, :96], x[:, 1, :96]))
            self.assertTrue(bool((y[:, 0] != y[:, 1]).all()))
            self.assertEqual(int(data['anchors'].sum()), len(x)//2)
            for pair, targets, manifest in zip(x, y, data['manifest']):
                self.assertNotIn(manifest['group_id'], groups)
                groups.add(manifest['group_id'])
                for row, target in zip(pair, targets):
                    visible = decode(row.tolist())
                    self.assertEqual(group_id(visible['edges']), manifest['group_id'])
                    self.assertEqual(partition(manifest['group_id']), 'train' if pool == 'train' else 'validation')
                    for table in TABLES.values():
                        answer, path = solve(visible, table)
                        self.assertEqual((answer, len(path)), (int(target), 1))

    def test_pair_batch_uses_same_graph_exposures_and_transforms_control_labels(self):
        from src.multi_query import validate_config, build_bank, paired_batch
        bank = build_bank(validate_config(small_config(), LEAD), ROOT)
        data = bank['pools']['train']
        idx = torch.tensor([3, 0])
        global_rng = torch.get_rng_state().clone()
        single_x, single_y = paired_batch(data, idx, 'single', 566, 2, fresh=True)
        multi_x, multi_y = paired_batch(data, idx, 'multi', 566, 2, fresh=True)
        self.assertEqual(single_x.shape, (4, 100))
        self.assertTrue(torch.equal(global_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(single_x[:, :96], multi_x[:, :96]))
        self.assertTrue(torch.equal(multi_x[::2, :96], multi_x[1::2, :96]))
        self.assertTrue(torch.equal(single_x[::2], single_x[1::2]))
        self.assertTrue(torch.equal(single_y[::2], single_y[1::2]))
        self.assertTrue(torch.equal(multi_y, data['targets'][idx].flatten()))
        for x, y in ((single_x, single_y), (multi_x, multi_y)):
            for row, target in zip(x.tolist(), y.tolist()):
                self.assertEqual(solve(decode(row), TABLES['parallel'])[0], target)
        with self.assertRaises(ValueError):
            paired_batch(data, idx, 'typo', 566, 2, fresh=True)

    def test_pair_summary_counts_joint_correct_and_invariance(self):
        from src.multi_query import pair_summary
        labels = torch.tensor([[0, 1], [2, 3], [4, 5]])
        predictions = torch.tensor([[0, 1], [2, 2], [5, 4]])
        logits = torch.nn.functional.one_hot(predictions.flatten(), 6).float()[:, None, :].repeat(1, 8, 1)
        result = pair_summary(logits, labels, 8)
        self.assertEqual(result['correct'], 3)
        self.assertEqual(result['both_correct'], 1)
        self.assertEqual(result['unchanged_predictions'], 1)
        self.assertEqual(result['families'], 3)
        with self.assertRaises(ValueError):
            pair_summary(logits, labels[:, :1].repeat(1, 2), 8)

    def test_yaml_smoke_saves_matching_schedules_and_selected_roles(self):
        from scripts.run_queue import run_pending
        cfg = small_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'queue').mkdir()
            (root/'queue/test.yaml').write_text(yaml.safe_dump(dict(task='multi_query', config='configs/smoke.yaml',
                owner=LEAD, purpose='paired smoke test', expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config', return_value=cfg):
                result = run_pending(root=root, member=LEAD, limit=1)
            self.assertEqual(result, dict(done=1, failed=0))
            folder = next((root/'runs').iterdir())
            metrics = json.loads((folder/'metrics.json').read_text())
            a, b = [metrics['arms'][name] for name in ('single', 'multi')]
            for key in ('initial_parameter_hash', 'schedule_hash', 'updates', 'presented_rows'):
                self.assertEqual(a[key], b[key])
            self.assertEqual(a['presented_rows'], 8)
            self.assertFalse(metrics['retrieval_gate_passed'])
            self.assertEqual(metrics['acceptance_evaluation_order'], 'after both selected checkpoints frozen')
            for arm in ('single', 'multi'):
                for role in ('selected', 'final'):
                    checkpoint = torch.load(folder/f'checkpoints/{arm}-{role}.pt', weights_only=True)
                    row = metrics['arms'][arm][role]
                    self.assertEqual(row['step'], checkpoint['steps'])
                    self.assertEqual(row['acceptance']['original']['families'], 2)
                    trace = torch.load(folder/f'traces/{arm}-{role}-acceptance-original.pt', weights_only=True)
                    self.assertTrue(bool(torch.isfinite(trace['logits']).all()))
                    self.assertEqual(trace['checkpoint_id'], row['checkpoint_id'])
            self.assertEqual(load_config(folder/'config.yaml')['data']['train_depths'], [1])

    def test_config_rejects_oversized_smoke_and_unapproved_real_phases(self):
        from src.multi_query import validate_config
        cfg = small_config()
        cfg['multi_query']['acceptance_examples'] = 800
        with self.assertRaises(ValueError): validate_config(cfg, LEAD)
        cfg = small_config()
        cfg['training']['batch_size'] = 3
        with self.assertRaises(ValueError): validate_config(cfg, LEAD)
        cfg = small_config()
        cfg['multi_query']['phase'] = 'pilot'
        with self.assertRaises(ValueError): validate_config(cfg, LEAD)
        cfg = load_config(ROOT/'configs/multi_query_overfit.yaml')
        with self.assertRaises(PermissionError): validate_config(cfg, 'Tyler Davis')
        cfg = load_config(ROOT/'configs/multi_query_pilot.yaml')
        cfg['multi_query']['budget_frozen'] = False
        with self.assertRaises(ValueError): validate_config(cfg, LEAD)

    def test_frozen_bank_rejects_modified_inputs_sources_and_manifest(self):
        from src.multi_query import build_bank, validate_config, save_bank, frozen_bank, SOURCES
        from src.serialization import file_hash
        cfg = validate_config(small_config(), LEAD)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Small, real-partition input fixture; no model execution or real training eligibility.
            old = root/'runs/old'
            old.mkdir(parents=True)
            torch.save(dict(acceptance=[]), old/'bank.pt')
            (old/'run.json').write_text(json.dumps(dict(status='ok')))
            (old/'metrics.json').write_text(json.dumps(dict(phase='preflight', experiment='serialization_v1',
                                                           bank_sha256=file_hash(old/'bank.pt'))))
            cfg['stage'] = 'multi_query'
            cfg['multi_query'].update(phase='preflight', namespace='multi-query-v1', exclude_acceptance_run='old')
            with Run(cfg, 'unit input fixture', LEAD, 'unittest', root=root, run_id='fixture') as run:
                save_bank(build_bank(cfg, root), run)
            cfg['multi_query']['preflight_run'] = 'fixture'
            frozen_bank(cfg, root)
            with patch('src.multi_query.source_hashes', return_value={SOURCES[0]: 'changed'}):
                with self.assertRaisesRegex(ValueError, 'stale'): frozen_bank(cfg, root)
            path = run.path/'bank.pt'
            original = path.read_bytes()
            bank = torch.load(path, weights_only=True)
            bank['pools']['train']['targets'][0, 0] = 99
            torch.save(bank, path)
            with self.assertRaisesRegex(ValueError, 'bank or manifest'): frozen_bank(cfg, root)
            path.write_bytes(original)
            (run.path/'manifest.jsonl').write_text('tampered')
            with self.assertRaisesRegex(ValueError, 'bank or manifest'): frozen_bank(cfg, root)

    def test_duplicate_family_and_wrong_gold_are_rejected(self):
        from src.multi_query import validate_config, build_bank, validate_bank
        cfg = validate_config(small_config(), LEAD)
        bank = build_bank(cfg, ROOT)
        broken = copy.deepcopy(bank)
        broken['pools']['train']['targets'][0, 0] = 99
        with self.assertRaises(ValueError): validate_bank(broken, cfg)
        broken = copy.deepcopy(bank)
        data = broken['pools']['selection']
        data['tokens'][1], data['targets'][1] = data['tokens'][0], data['targets'][0]
        data['manifest'][1] = data['manifest'][0]
        with self.assertRaisesRegex(ValueError, 'Repeated family'): validate_bank(broken, cfg)

    def test_smoke_calibration_times_only_measured_cap8_updates(self):
        from src.multi_query import run_multi_query
        cfg = small_config()
        cfg['multi_query']['phase'] = 'calibrate'
        cfg['training'].update(warmup_steps=1, fixed_horizon=8)
        with tempfile.TemporaryDirectory() as tmp:
            with Run(cfg, 'short unit calibration', LEAD, 'unittest', root=tmp) as run:
                run_multi_query(cfg, run, LEAD)
            self.assertNotIn('retrieval_gate_passed', run.metrics)
            self.assertFalse(list((run.path/'checkpoints').glob('*.pt')))
            for arm in ('single', 'multi'):
                result = run.metrics['arms'][arm]
                self.assertEqual(result['updates'], 3)
                self.assertEqual(len(result['step_seconds']), 2)
                self.assertEqual(result['measured_steps'], 2)
                self.assertGreater(result['seconds_per_step'], 0)
                history = torch.load(run.path/f'traces/{arm}-history.pt', weights_only=True)
                self.assertEqual([r['horizon'] for r in history], [8, 8, 8])

    def test_calibration_requires_cap8_even_for_smoke(self):
        from src.multi_query import validate_config
        for horizon in (None, 4):
            cfg = small_config()
            cfg['multi_query']['phase'] = 'calibrate'
            if horizon is not None: cfg['training']['fixed_horizon'] = horizon
            with self.assertRaisesRegex(ValueError, 'cap8'): validate_config(cfg, LEAD)

    def test_calibration_gate_verifies_saved_history_and_timing_arrays(self):
        from src.multi_query import check_gates
        from src.serialization import file_hash
        from src.runtime import digest
        cfg = load_config(ROOT/'configs/multi_query_pilot.yaml')
        cfg['multi_query']['preflight_run'] = 'bank'
        cfg['multi_query']['prerequisites'] = dict(smoke='smoke', overfit='overfit', calibrate='calibrate')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'checkpoints').mkdir()
            (root/'traces').mkdir()
            history = [dict(step=i+1, family_indices=list(range(16)), horizon=8, loss=1.) for i in range(520)]
            schedule = [{k: r[k] for k in ('step', 'family_indices', 'horizon')} for r in history]
            calibration, overfit = dict(arms={}), dict(arms={})
            for arm in ('single', 'multi'):
                torch.save(history, root/f'traces/{arm}-history.pt')
                (root/f'checkpoints/{arm}-final.pt').write_bytes(b'fixture')
                (root/f'traces/{arm}-overfit.pt').write_bytes(b'fixture')
                overfit['arms'][arm] = dict(train_accuracy=1., presented_examples=64, horizon=4,
                    checkpoint_id=file_hash(root/f'checkpoints/{arm}-final.pt'), trace_sha256=file_hash(root/f'traces/{arm}-overfit.pt'))
                calibration['arms'][arm] = dict(measured_steps=500, warmup_steps=20, cap=8,
                    seconds_per_step=.05, step_seconds=[.05]*500, updates=520, presented_rows=16640,
                    history_sha256=file_hash(root/f'traces/{arm}-history.pt'), schedule_hash=digest(schedule),
                    initial_parameter_hash='same', unique_parameters=265863)
            def fixture(config, root_arg, run_id, phase):
                metrics = calibration if phase == 'calibrate' else overfit
                return root, dict(device='mps', dtype='float32'), metrics, cfg
            with patch('src.multi_query.evidence', side_effect=fixture):
                check_gates(cfg, root)
                calibration['arms']['single']['step_seconds'] = [.05]
                with self.assertRaises(ValueError): check_gates(cfg, root)
                calibration['arms']['single']['step_seconds'] = [.05]*500
                torch.save(history[:3], root/'traces/single-history.pt')
                with self.assertRaises(ValueError): check_gates(cfg, root)
                calibration['arms']['single']['history_sha256'] = file_hash(root/'traces/single-history.pt')
                with self.assertRaises(ValueError): check_gates(cfg, root)

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS unavailable')
    def test_mps_pair_batch_has_finite_gradients(self):
        from src.multi_query import validate_config, build_bank, paired_batch
        from src.serialization import build_model
        cfg = validate_config(small_config(), LEAD)
        data = build_bank(cfg, ROOT)['pools']['train']
        for arm in ('single', 'multi'):
            model = build_model(cfg, torch.device('mps'))
            x, y = paired_batch(data, torch.tensor([0, 1]), arm, 566, 1, fresh=True)
            loss = torch.nn.functional.cross_entropy(model.rollout(x.to('mps'), 2)[0][:, -1], y.to('mps'))
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(grads and all(bool(torch.isfinite(g).all()) for g in grads))
