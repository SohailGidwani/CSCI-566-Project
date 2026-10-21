import copy
import json
from pathlib import Path
import tempfile
import unittest

from src import evaluate
from src.runtime import LEAD, Run, load_config
from src.train import run_training


class SolverDiagnosticTests(unittest.TestCase):
    def test_replays_selected_and_final_on_exact_source_examples(self):
        config = load_config('configs/smoke.yaml')
        config['training'].update(device='cpu', steps=2, check_every=1)
        config['data'].update(train_examples=8, validation_examples=6, train_depths=[1, 2, 3, 4])
        with tempfile.TemporaryDirectory() as tmp:
            with Run(config, 'diagnostic source fixture', LEAD, 'unittest', root=tmp, run_id='source') as source:
                run_training(config, source, LEAD, task='pilot')
            diagnostic = copy.deepcopy(config)
            diagnostic['diagnostic_source_run'] = 'source'
            with Run(diagnostic, 'diagnostic fixture', LEAD, 'unittest', root=tmp) as run:
                evaluate.diagnose_solver(diagnostic, run, LEAD)
                for name in config['conditions']:
                    result = run.metrics['conditions'][name]
                    self.assertEqual(result['final']['step'], 2)
                    self.assertEqual(result['selected']['step'], source.metrics['conditions'][name]['selection']['best_step'])
                    self.assertEqual(result['final']['training']['examples'], 8)
                    self.assertEqual(result['final']['validation_id']['examples'], 4)
                    self.assertEqual(len(result['final']['training']['accuracy_by_loop']), 16)
                    self.assertEqual(result['selected']['checkpoint_id'], source.metrics['conditions'][name]['checkpoint_id'])
                self.assertTrue(run.metrics['manifest_replay_verified'])
            # A changed target must be caught before checkpoint evaluation.
            manifest = Path(tmp)/'runs/source/manifest.jsonl'
            records = [json.loads(line) for line in manifest.read_text().splitlines()]
            records[0]['answer'] = (records[0]['answer']+1) % 6
            manifest.write_text(''.join(json.dumps(record)+'\n' for record in records))
            with Run(diagnostic, 'bad replay fixture', LEAD, 'unittest', root=tmp) as run:
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    evaluate.diagnose_solver(diagnostic, run, LEAD)
