import json
import hashlib
from pathlib import Path
import tempfile
import unittest

from src.runtime import Run, load_config, require_training_machine
from scripts.run_queue import run_pending


class RuntimeTests(unittest.TestCase):
    def test_run_persists_success_and_failure_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_config('configs/smoke.yaml')
            with Run(cfg, 'test', 'Tyler Davis', 'test command', root=root, run_id='ok') as run:
                run.metrics['actual'] = 3
            self.assertEqual(json.loads((root/'runs/ok/metrics.json').read_text())['actual'], 3)
            self.assertEqual(json.loads((root/'runs/ok/run.json').read_text())['status'], 'ok')
            snapshot = root/'runs/ok/source/src/data/generator.py'
            self.assertTrue(snapshot.exists())
            self.assertEqual(hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                             json.loads((root/'runs/ok/run.json').read_text())['source_files']['src/data/generator.py'])
            self.assertIn('ran by Sohail for Tyler Davis', (root/'notes/runs/ok.md').read_text())
            with self.assertRaisesRegex(RuntimeError, 'deliberate'):
                with Run(cfg, 'test', 'Tyler Davis', 'test command', root=root, run_id='bad'):
                    raise RuntimeError('deliberate')
            self.assertEqual(json.loads((root/'runs/bad/run.json').read_text())['status'], 'failed')
            with self.assertRaises(FileExistsError):
                with Run(cfg, 'test', 'Tyler', 'cmd', root=root, run_id='ok'):
                    pass

    def test_queue_runs_and_logs_failed_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'queue').mkdir()
            (root/'queue/01.yaml').write_text('config: configs/smoke.yaml\npurpose: integration\nowner: Tyler Davis\nexpected_wall_time: 2 minutes\ntask: smoke\n')
            (root/'queue/02.yaml').write_text('config: configs/missing.yaml\npurpose: bad config\nowner: Tyler Davis\nexpected_wall_time: 1 minute\ntask: smoke\n')
            calls = []
            def execute(task, config, run, member):
                calls.append(task)
                run.metrics['actual'] = 1
            result = run_pending(root, 'Sohail Haresh Gidwani', execute=execute)
            self.assertEqual(result, {'done': 1, 'failed': 1})
            self.assertEqual(calls, ['smoke'])
            self.assertTrue((root/'queue/done/01.yaml').exists())
            self.assertTrue((root/'queue/failed/02.yaml').exists())
            self.assertEqual(len(list((root/'notes/runs').glob('*.md'))), 2)

    def test_real_compute_requires_member_and_verified_hardware(self):
        with self.assertRaises(PermissionError):
            require_training_machine('Tyler Davis', {'chip_type': 'Apple M4 Pro'})
        with self.assertRaises(PermissionError):
            require_training_machine('Sohail Haresh Gidwani', {'chip_type': 'other'})
        require_training_machine('Sohail Haresh Gidwani', {'chip_type': 'Apple M4 Pro'})

    def test_malformed_yaml_and_killed_requests_get_run_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'queue').mkdir()
            (root/'queue/bad.yaml').write_text('purpose: [\n')
            result = run_pending(root, 'Tyler Davis')
            self.assertEqual(result['failed'], 1)
            notes = list((root/'notes/runs').glob('*.md'))
            self.assertEqual(len(notes), 1)
            self.assertIn('failed', notes[0].read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = load_config('configs/smoke.yaml')
            with self.assertRaises(KeyboardInterrupt):
                with Run(cfg, 'kill test', 'Tyler Davis', 'unittest', root=root, run_id='kill'):
                    raise KeyboardInterrupt()
            self.assertEqual(json.loads((root/'runs/kill/run.json').read_text())['status'], 'killed')

    def test_invalid_utf8_request_is_preserved_and_logged_as_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'queue').mkdir()
            (root/'queue/bad.yaml').write_bytes(b'\xff')
            result = run_pending(root, 'Tyler Davis')
            self.assertEqual(result['failed'], 1)
            self.assertTrue((root/'queue/failed/bad.yaml').exists())
            records = list((root/'runs').glob('*/run.json'))
            self.assertEqual(len(records), 1)
            self.assertEqual(json.loads(records[0].read_text())['status'], 'failed')
            self.assertEqual((records[0].parent/'request.yaml').read_bytes(), b'\xff')

    def test_smoke_config_never_exposes_ood(self):
        cfg = load_config('configs/smoke.yaml')
        self.assertEqual(cfg['model']['width'], 32)
        self.assertLessEqual(max(cfg['data']['train_depths']), 6)

    def test_smoke_cannot_bypass_compute_ownership_with_large_shapes(self):
        from src.train import run_training
        from scripts.calibrate import calibrate
        for section, key, value in [('model', 'ffn_width', 129), ('training', 'max_steps', 9),
                                    ('data', 'validation_examples', 129), ('training', 'warmup_steps', 3),
                                    ('training', 'batch_size', 33)]:
            cfg = load_config('configs/smoke.yaml')
            cfg[section][key] = value
            for task in [lambda: run_training(cfg, None, 'Tyler Davis', 'smoke'),
                         lambda: calibrate(cfg, None, 'Tyler Davis')]:
                with self.subTest(section=section, key=key):
                    with self.assertRaisesRegex(ValueError, 'Smoke'):
                        task()
