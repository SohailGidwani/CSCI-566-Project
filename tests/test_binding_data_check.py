import copy
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from scripts.binding_data_check import check_split, run_check
from src.data.generator import make_dataset
from src.data.solver import unique_path
from src.runtime import LEAD, Run, digest, load_config


class BindingDataCheckTests(unittest.TestCase):
    def test_generic_cpu_smoke_logs_resolved_depth_one_config(self):
        config = load_config('configs/smoke.yaml')
        config['data'].update(train_examples=4, validation_examples=4)
        original = copy.deepcopy(config)
        with tempfile.TemporaryDirectory() as tmp:
            with Run(config, 'binding data smoke fixture', LEAD, 'unittest', root=Path(tmp)) as run:
                run_check(config, run)
            self.assertEqual(config, original)
            saved = yaml.safe_load((run.path/'config.yaml').read_text())
            self.assertEqual(saved['data']['train_depths'], [1])
            self.assertEqual(saved['data']['validation_depths'], [1])
            self.assertEqual(saved['binding']['examples_per_split'], 4)
            self.assertEqual(run.record['config_hash'], digest(saved))
            self.assertIn('smoke_overrides', run.record)
            self.assertEqual(run.record['device'], 'cpu')
            self.assertEqual(run.metrics['model_executions'], 0)
            self.assertEqual(run.metrics['optimizer_steps'], 0)
            for result in run.metrics['splits'].values():
                self.assertEqual(result['cases'], 4)
                self.assertTrue(result['all_variant_targets_checked'])
            note = (Path(tmp)/'notes/runs'/f'{run.run_id}.md').read_text()
            self.assertEqual(json.loads(note.split('```json\n')[1].split('```')[0]), run.metrics)

    def test_counts_reject_invalid_requests_and_mean_uses_sample_size(self):
        pairs = make_dataset(2, [1], 566, 'train')
        for count in [0, -1, True, 1.5, 64]:
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'count|case'):
                check_split(pairs, 'train', count)
        result = check_split(pairs, 'train', 2)
        self.assertEqual(result['cases'], 2)
        self.assertEqual(result['path_edge_index']['mean'],
                         sum(unique_path(p['parallel']['visible'])[0] for p in pairs)/2)
