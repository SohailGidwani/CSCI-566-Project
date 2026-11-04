import copy
import importlib
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from scripts.run_queue import execute_task, run_pending
from src.data.generator import make_dataset
from src.runtime import LEAD, ROOT, Run, load_config


class BindingAblationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec('src.binding_ablation'), 'ablation runner not implemented')
        self.module = importlib.import_module('src.binding_ablation')
        torch.set_num_threads(1)

    def small_config(self, phase='smoke'):
        cfg = self.module.normalize_smoke(load_config('configs/smoke.yaml'))
        cfg['data'].update(train_examples=8, validation_examples=8)
        cfg['model'].update(width=8, attention_heads=2, ffn_width=16)
        cfg['training'].update(device='cpu', steps=2, batch_size=4, check_every=1)
        cfg['ablation'].update(phase=phase, probe_examples=2)
        return cfg

    def source_fixture(self, root, cfg):
        source = root/'runs/source'
        source.mkdir(parents=True)
        saved = copy.deepcopy(cfg)
        saved.update(stage='retrieval', conditions=['parallel'])
        (source/'config.yaml').write_text(yaml.safe_dump(saved))
        (source/'run.json').write_text(json.dumps(dict(status='ok', source_files=self.module.source_hashes(self.module.DATA_SOURCES))))
        (source/'metrics.json').write_text(json.dumps(dict(diagnostic='retrieval')))
        pairs = make_dataset(8, [1], cfg['seed'], 'train') + make_dataset(8, [1], cfg['seed'], 'validation')
        (source/'manifest.jsonl').write_text(''.join(json.dumps(rec['audit'], sort_keys=True)+'\n' for pair in pairs for rec in pair.values()))
        cfg.update(stage='binding_ablation')
        cfg['ablation'].update(phase='preflight', source_run='source')
        return source

    def test_preflight_cache_checks_original_manifest_and_rejects_tampering(self):
        cfg = self.small_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.source_fixture(root, cfg)
            with Run(cfg, 'preflight fixture', LEAD, 'unittest', root=root, run_id='bank') as run:
                self.module.run_binding_ablation(cfg, run, LEAD)
            self.assertEqual(run.metrics['model_executions'], 0)
            self.assertTrue(run.metrics['manifest_replay_verified'])
            cfg['ablation']['data_preflight'] = 'bank'
            train, validation = self.module.load_bank(cfg, root)
            self.assertEqual((len(train), len(validation)), (8, 8))
            cache = run.path/'bank.pt'
            original = cache.read_bytes()
            cache.write_bytes(original+b'changed')
            with self.assertRaisesRegex(ValueError, 'cache'):
                self.module.load_bank(cfg, root)
            cache.write_bytes(original)
            manifest = source/'manifest.jsonl'
            rows = [json.loads(row) for row in manifest.read_text().splitlines()]
            rows[0]['answer'] = (rows[0]['answer']+1) % 6
            manifest.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with Run(cfg, 'bad preflight fixture', LEAD, 'unittest', root=root) as bad:
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    self.module.run_binding_ablation(cfg, bad, LEAD)

    def test_cpu_smoke_saves_both_roles_and_paired_histories(self):
        cfg = self.small_config()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            with Run(cfg, 'ablation fixture', LEAD, 'unittest', root=Path(tmp)) as run:
                execute_task('binding_ablation', cfg, run, LEAD)
            self.assertTrue(run.metrics['gate_passed'])
            self.assertEqual(set(run.metrics['arms']), {'pointwise', 'edge'})
            pointwise, edge = (run.metrics['arms'][arm] for arm in ['pointwise', 'edge'])
            for key in ['initial_parameter_hash', 'unique_parameters', 'horizon_sequence_sha256']:
                self.assertEqual(pointwise[key], edge[key], key)
            for arm, result in run.metrics['arms'].items():
                for role in ['selected', 'final']:
                    self.assertIn('accuracy_by_loop', result[role]['validation_id'])
                    trace = torch.load(run.path/f'traces/{arm}-{role}-validation.pt', weights_only=True)
                    self.assertEqual(tuple(trace['logits'].shape), (8, 16, 6))
                    self.assertEqual(tuple(trace['raw_halt_logits'].shape), (8, 16))
                    probe = result[role]['binding']['validation_id']
                    self.assertEqual(probe['original']['prediction_agreement'], 1.0)
                    self.assertEqual(probe['query_relation']['target_change_fraction'], 1.0)
                    self.assertEqual(probe['entity_names']['target_change_fraction'], 0.0)
            path = run.path/'checkpoints/pointwise.pt'
            with self.assertRaisesRegex(ValueError, 'arm'):
                self.module.load_model_checkpoint(path, 'edge', cfg, pointwise['selected']['checkpoint_id'], run.record['source_hash'], 'cpu')

    def test_checkpoint_rejects_same_arm_with_different_resolved_config(self):
        cfg = self.small_config()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'pointwise.pt'
            torch.save(dict(arm='pointwise', model_class='LocalBindingTransformer',
                            config=cfg, source_hash='source', model={}), path)
            import hashlib
            checkpoint_id = hashlib.sha256(path.read_bytes()).hexdigest()
            for field in ['seed', 'source_run', 'learning_rate']:
                changed = copy.deepcopy(cfg)
                if field == 'seed':
                    changed['seed'] += 1
                elif field == 'source_run':
                    changed['ablation']['source_run'] = 'different-source'
                else:
                    changed['training']['learning_rate'] *= 2
                with self.subTest(field=field), patch('src.binding_ablation.build_model') as builder:
                    with self.assertRaisesRegex(ValueError, 'config'):
                        self.module.load_model_checkpoint(path, 'pointwise', changed,
                                                          checkpoint_id, 'source', 'cpu')
                    builder.assert_not_called()

    def test_short_cpu_calibration_uses_changed_models_and_only_measured_steps(self):
        cfg = self.small_config('calibrate')
        cfg['training'].update(fixed_horizon=2, warmup_steps=1)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            with Run(cfg, 'calibration fixture', LEAD, 'unittest', root=Path(tmp)) as run:
                self.module.run_binding_ablation(cfg, run, LEAD)
            self.assertTrue(run.metrics['calibration_complete'])
            for arm, result in run.metrics['arms'].items():
                self.assertEqual(result['measured_steps'], 2)
                self.assertEqual(result['warmup_steps'], 1)
                self.assertEqual(result['model_class'], 'LocalBindingTransformer')
                self.assertGreater(result['seconds_per_step'], 0)

    def test_real_phases_require_machine_and_new_evidence_before_model_work(self):
        cfg = load_config('configs/binding_ablation_overfit.yaml')
        with patch('src.binding_ablation.require_training_machine', side_effect=PermissionError('M4 guard')):
            with self.assertRaisesRegex(PermissionError, 'M4 guard'):
                self.module.run_binding_ablation(cfg, None, 'Tyler Davis')
        with tempfile.TemporaryDirectory() as tmp, patch('src.binding_ablation.require_training_machine'):
            with Run(cfg, 'missing evidence', LEAD, 'unittest', root=Path(tmp)) as run:
                with self.assertRaisesRegex(ValueError, 'preflight|smoke'):
                    self.module.run_binding_ablation(cfg, run, LEAD)

    def test_legacy_calibration_cannot_certify_the_changed_model(self):
        cfg = load_config('configs/binding_ablation_calibration.yaml')
        cfg['ablation']['prerequisites']['calibration'] = 'old'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'runs/old'
            folder.mkdir(parents=True)
            (folder/'run.json').write_text(json.dumps(dict(status='ok', device='mps', source_files=self.module.source_hashes(self.module.EXPERIMENT_SOURCES))))
            (folder/'metrics.json').write_text(json.dumps(dict(calibration_only=True, measured_steps=500, cap=8, batch_size=32)))
            (folder/'config.yaml').write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, 'ablation|phase|experiment'):
                self.module.check_evidence(cfg, root, 'calibration')

    def test_real_smoke_phase_cannot_bypass_overfit_and_calibration(self):
        cfg = load_config('configs/binding_ablation_overfit.yaml')
        cfg['ablation']['phase'] = 'smoke'
        cfg['training'].update(learning_rate=.0003, fixed_horizon=None)
        with patch('src.binding_ablation.require_training_machine'):
            with self.assertRaisesRegex(ValueError, 'real.*phase|Real.*phase'):
                self.module._validate(cfg, LEAD)

    def test_smoke_evidence_rejects_config_tampering(self):
        cfg = self.small_config()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with Run(cfg, 'smoke evidence fixture', LEAD, 'unittest', root=root, run_id='smoke') as run:
                self.module.run_binding_ablation(cfg, run, LEAD)
            cfg['ablation']['prerequisites'] = {'smoke': 'smoke'}
            self.module.check_evidence(cfg, root, 'smoke')
            prior = yaml.safe_load((run.path/'config.yaml').read_text())
            prior['seed'] += 1
            (run.path/'config.yaml').write_text(yaml.safe_dump(prior))
            with self.assertRaisesRegex(ValueError, 'config.*hash|config.*fingerprint'):
                self.module.check_evidence(cfg, root, 'smoke')

    def test_generic_smoke_config_records_explicit_depth_one_overrides(self):
        cfg = load_config('configs/smoke.yaml')
        resolved = self.module.normalize_smoke(cfg)
        self.assertEqual(cfg['data']['train_depths'], [1, 2, 3, 4, 5, 6])
        self.assertEqual(resolved['data']['train_depths'], [1])
        self.assertEqual(resolved['conditions'], ['parallel'])
        self.assertEqual(resolved['ablation']['arms'], ['pointwise', 'edge'])

    def test_yaml_queue_dispatch_runs_bounded_cpu_smoke(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root/'queue').mkdir()
            (root/'queue/ablation.yaml').write_text(yaml.safe_dump(dict(config='configs/binding_ablation_smoke.yaml', purpose='CPU ablation fixture', owner='Sohail Haresh Gidwani', expected_wall_time='test only', task='binding_ablation')))
            self.assertEqual(run_pending(root, LEAD, limit=1), {'done': 1, 'failed': 0})
            self.assertTrue((root/'queue/done/ablation.yaml').is_file())
