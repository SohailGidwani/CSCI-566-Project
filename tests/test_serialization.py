import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.data.encode import encode, decode
from src.data.generator import make_dataset, group_id
from src.data.operators import TABLES
from src.data.solver import solve
from src.models.recurrent import RecurrentTransformer
from src.runtime import ROOT, LEAD, Run, load_config, seed_all
from src.train import train_steps


class SerializationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = make_dataset(8, [1], 566, 'train')
        cls.tokens = torch.tensor([encode(p['parallel']['visible']) for p in cls.pairs])
        cls.targets = torch.tensor([p['parallel']['target'] for p in cls.pairs])

    def test_fresh_views_keep_query_labels_triplets_and_global_rng(self):
        from src.serialization import serialize_tokens, acceptance_views
        original = self.tokens.clone()
        state = torch.get_rng_state().clone()
        changed = serialize_tokens(original, 17)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(original, self.tokens))
        self.assertTrue(torch.equal(changed, serialize_tokens(original, 17)))
        self.assertFalse(torch.equal(changed, serialize_tokens(original, 18)))
        for i, row in enumerate(changed.tolist()):
            visible = decode(row)
            self.assertEqual(group_id(visible['edges']), self.pairs[i]['parallel']['audit']['group_id'])
            for table in TABLES.values():
                self.assertEqual(solve(visible, table)[0], int(self.targets[i]))
        views = acceptance_views(original, self.targets, 56)
        for name, (tokens, targets) in views.items():
            for i, row in enumerate(tokens.tolist()):
                self.assertEqual(solve(decode(row), TABLES['parallel'])[0], int(targets[i]))
            self.assertTrue(torch.equal(targets, (self.targets+1) % 6 if name == 'query_relation' else self.targets))
        self.assertTrue(torch.equal(views['entity_names'][0][:, 1:96:3], original[:, 1:96:3]))
        self.assertTrue(torch.equal(views['edge_order'][0][:, 96:], original[:, 96:]))

    def test_training_transform_preserves_paired_schedule(self):
        from src.serialization import serialize_tokens
        histories = []
        for augmented in (False, True):
            seed_all(566)
            model = RecurrentTransformer(16, 4, 32, 0.)
            seen = []
            def transform(batch, step):
                seen.append(batch.clone())
                return serialize_tokens(batch, step) if augmented else batch
            result = train_steps(model, self.tokens, self.targets, 3, 4, .001,
                                 cap=2, batch_transform=transform)
            histories.append((seen, result))
        self.assertEqual(histories[0][1]['horizon_history'], histories[1][1]['horizon_history'])
        self.assertTrue(torch.equal(histories[0][1]['index_rng_state'], histories[1][1]['index_rng_state']))
        self.assertEqual(len(histories[0][0]), 3)
        for a, b in zip(histories[0][0], histories[1][0]):
            self.assertTrue(torch.equal(a, b))

    def test_smoke_queue_saves_matched_roles_and_acceptance_after_selection(self):
        from scripts.run_queue import run_pending
        config = load_config(ROOT/'configs/smoke.yaml')
        config['data'].update(train_examples=8, validation_examples=4)
        config['training'].update(steps=2, batch_size=4, device='cpu')
        config['serialization'] = dict(phase='smoke', acceptance_examples=4)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'queue').mkdir()
            import yaml
            (root/'queue/serialization.yaml').write_text(yaml.safe_dump(dict(
                task='serialization', config='configs/smoke.yaml', purpose='test', owner=LEAD,
                expected_wall_time='seconds')))
            from unittest.mock import patch
            with patch('scripts.run_queue.load_config', return_value=config):
                result = run_pending(root=root, member=LEAD, limit=1)
            self.assertEqual(result, {'done': 1, 'failed': 0})
            folder = next((root/'runs').iterdir())
            metrics = json.loads((folder/'metrics.json').read_text())
            a, b = [metrics['arms'][key] for key in ('fixed', 'augmented')]
            for key in ('initial_parameter_hash', 'index_rng_state_sha256', 'horizon_sequence_sha256'):
                self.assertEqual(a[key], b[key])
            self.assertEqual(metrics['acceptance_evaluation_order'], 'after both selected checkpoints frozen')
            for arm in ('fixed', 'augmented'):
                for role in ('selected', 'final'):
                    payload = torch.load(folder/f'checkpoints/{arm}-{role}.pt', weights_only=True)
                    self.assertEqual(payload['arm'], arm)
                    self.assertEqual(metrics['arms'][arm][role]['acceptance']['original']['examples'], 4)
            self.assertFalse(metrics['retrieval_gate_passed'])
            saved_config = load_config(folder/'config.yaml')
            self.assertEqual(saved_config['data']['train_depths'], [1])

    def test_real_gate_and_smoke_bounds_cannot_be_bypassed(self):
        from src.serialization import validate_config
        config = load_config(ROOT/'configs/serialization_overfit.yaml')
        with self.assertRaises(PermissionError):
            validate_config(config, 'Manaswi Kalyan')
        config['stage'] = 'smoke'
        with self.assertRaises(ValueError):
            validate_config(config, LEAD)
        config = load_config(ROOT/'configs/smoke.yaml')
        config['serialization'] = dict(phase='smoke', acceptance_examples=10000)
        with self.assertRaises(ValueError):
            validate_config(config, LEAD)

    def test_frozen_bank_rejects_modified_data_manifest_and_sources(self):
        from src.serialization import build_bank, bank_identity, frozen_bank, file_hash, source_hashes, SOURCES, EXPERIMENT, normalize
        from src.runtime import digest
        import yaml
        config = normalize(load_config(ROOT/'configs/smoke.yaml'))
        config['data'].update(train_examples=8, validation_examples=4)
        config['serialization'].update(acceptance_examples=4, phase='preflight', preflight_run='frozen')
        bank = build_bank(config, ROOT)
        # Smoke must never expose the real acceptance partition before selection.
        self.assertTrue(all(p['parallel']['audit']['split'] == 'validation' for p in bank['acceptance']))
        groups = [{p['parallel']['audit']['group_id'] for p in bank[key]} for key in ('train','selection','acceptance')]
        self.assertEqual(len(groups[2]), 4)
        self.assertFalse(groups[0] & groups[2] or groups[1] & groups[2])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'runs/frozen'
            folder.mkdir(parents=True)
            torch.save(bank, folder/'bank.pt')
            (folder/'manifest.jsonl').write_text('frozen fixture\n')
            record = dict(status='ok', config_hash=digest(config), source_files=source_hashes(SOURCES))
            metrics = dict(experiment=EXPERIMENT, phase='preflight', gate_passed=True, model_executions=0,
                           bank_sha256=file_hash(folder/'bank.pt'), bank_identity=bank_identity(bank),
                           manifest_sha256=file_hash(folder/'manifest.jsonl'))
            (folder/'config.yaml').write_text(yaml.safe_dump(config))
            (folder/'run.json').write_text(json.dumps(record))
            (folder/'metrics.json').write_text(json.dumps(metrics))
            frozen_bank(config, root)
            for filename in ('bank.pt', 'manifest.jsonl'):
                path = folder/filename
                old = path.read_bytes()
                path.write_bytes(old+b'changed')
                with self.assertRaises(ValueError):
                    frozen_bank(config, root)
                path.write_bytes(old)
            record['source_files']['src/train.py'] = 'changed'
            (folder/'run.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                frozen_bank(config, root)

    def test_short_calibration_counts_only_measured_steps(self):
        from src.serialization import run_serialization
        config = load_config(ROOT/'configs/smoke.yaml')
        config['data'].update(train_examples=8, validation_examples=4)
        config['training'].update(steps=2, warmup_steps=1, batch_size=4, device='cpu')
        config['serialization'] = dict(phase='calibrate', acceptance_examples=4)
        with tempfile.TemporaryDirectory() as tmp:
            with Run(config, 'calibration fixture', LEAD, 'unittest', root=Path(tmp)) as run:
                run_serialization(config, run, LEAD)
            for result in run.metrics['arms'].values():
                self.assertEqual(result['measured_steps'], 2)
                self.assertEqual(result['warmup_steps'], 1)
                self.assertEqual(len(result['step_seconds']), 2)
                self.assertAlmostEqual(result['measured_wall_seconds'], sum(result['step_seconds']))
                self.assertGreater(result['seconds_per_step'], 0)
            self.assertNotIn('retrieval_gate_passed', run.metrics)

    def test_legacy_evidence_cannot_replace_current_smoke(self):
        from src.serialization import check_gate
        from src.runtime import digest
        import yaml
        config = load_config(ROOT/'configs/serialization_overfit.yaml')
        config['serialization']['prerequisites']['smoke'] = 'legacy'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'runs/legacy'
            folder.mkdir(parents=True)
            (folder/'config.yaml').write_text(yaml.safe_dump(config))
            (folder/'run.json').write_text(json.dumps(dict(status='ok', config_hash=digest(config))))
            (folder/'metrics.json').write_text(json.dumps(dict(gate_passed=True, phase='smoke', arms={'fixed':{},'augmented':{}})))
            with self.assertRaises(ValueError):
                check_gate(config, root, 'smoke')

    @unittest.skipUnless(torch.backends.mps.is_available(), 'MPS unavailable in this process')
    def test_mps_cpu_source_batch_transform_has_finite_gradients(self):
        from src.serialization import serialize_tokens
        seed_all(566)
        model = RecurrentTransformer(32, 4, 64).to('mps')
        result = train_steps(model, self.tokens, self.targets.to('mps'), 2, 4, .001, cap=2,
                             batch_transform=lambda batch, step: serialize_tokens(batch, step).to('mps'))
        self.assertTrue(all(torch.isfinite(torch.tensor(result['loss_history']))))


if __name__ == '__main__':
    unittest.main()
