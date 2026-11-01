"""Selected / final / constant_baseline roles must not be confused with minibatch CE."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from src.evaluate import summarize_learning_failure

FIXTURES = Path(__file__).resolve().parent/'fixtures'


class SummarizeLearningFailureTests(unittest.TestCase):
    def test_retrieval_emits_full_triad(self):
        result = summarize_learning_failure(FIXTURES/'retrieval')
        self.assertEqual(result['run_id'], 'fixture-retrieval')
        cond = result['conditions']['parallel']
        self.assertEqual(cond['selected']['step'], 250)
        self.assertAlmostEqual(cond['selected']['train_cap8'], 0.28333333134651184)
        self.assertAlmostEqual(cond['selected']['id_cap8'], 0.18000000715255737)
        self.assertAlmostEqual(cond['selected']['id_cap16'], 0.18000000715255737)
        self.assertAlmostEqual(cond['selected']['selection_ce'], 1.8831896781921387)
        self.assertEqual(cond['final']['status'], 'evaluated')
        self.assertEqual(cond['final']['step'], 2000)
        self.assertAlmostEqual(cond['final']['train_cap8'], 0.8799999952316284)
        self.assertAlmostEqual(cond['final']['id_cap8'], 0.1850000023841858)
        self.assertIn('final.id_cap16', cond['missing'])  # scalar logger fields are cap-8 only
        self.assertEqual(cond['constant_baseline']['class'], 4)
        self.assertAlmostEqual(cond['constant_baseline']['id_accuracy'], 0.20250000059604645)
        self.assertEqual(cond['constant_baseline']['training_counts'], [204, 207, 175, 205, 208, 201])
        self.assertNotAlmostEqual(cond['selected']['train_cap8'], cond['final']['train_cap8'])

    def test_data10k_marks_final_unevaluated_and_uses_analysis_baseline(self):
        metrics = json.loads((FIXTURES/'data10k'/'metrics.json').read_text())
        minibatch = metrics['conditions']['parallel']['final_minibatch_loss']
        result = summarize_learning_failure(FIXTURES/'data10k')
        cond = result['conditions']['parallel']
        self.assertEqual(cond['selected']['step'], 1000)
        self.assertAlmostEqual(cond['selected']['train_cap8'], 0.1915999948978424)
        self.assertAlmostEqual(cond['selected']['id_cap8'], 0.17000000178813934)
        self.assertAlmostEqual(cond['selected']['id_cap16'], 0.17499999701976776)
        self.assertAlmostEqual(cond['selected']['selection_ce'], 1.793341040611267)
        self.assertEqual(cond['final']['status'], 'unevaluated')
        self.assertNotIn('train_cap8', cond['final'])
        self.assertNotIn('id_cap8', cond['final'])
        self.assertNotEqual(cond['selected'].get('selection_ce'), minibatch)
        self.assertNotIn(minibatch, cond['selected'].values())
        self.assertNotIn(minibatch, cond['final'].values())
        self.assertEqual(cond['constant_baseline']['class'], 3)
        self.assertAlmostEqual(cond['constant_baseline']['id_accuracy'], 0.1525000035762787)
        self.assertEqual(cond['constant_baseline']['training_counts'], [1700, 1668, 1638, 1709, 1646, 1639])
        self.assertIn('final.step', cond['missing'])
        self.assertIn('final.train_cap8', cond['missing'])
        self.assertIn('final.id_cap8', cond['missing'])
        self.assertNotIn('constant_baseline', cond['missing'])

        latin = result['conditions']['sequential']
        self.assertEqual(latin['constant_baseline']['class'], 0)
        self.assertAlmostEqual(latin['constant_baseline']['id_accuracy'], 0.20999999344348907)

    def test_mixed_pilot_joins_diagnostic_final(self):
        alone = summarize_learning_failure(FIXTURES/'mixed_pilot')
        parallel = alone['conditions']['parallel']
        self.assertEqual(parallel['selected']['step'], 250)
        self.assertAlmostEqual(parallel['selected']['train_cap8'], 0.2991666793823242)
        self.assertAlmostEqual(parallel['selected']['id_cap8'], 0.1550000011920929)
        self.assertEqual(parallel['final']['status'], 'unevaluated')
        self.assertIn('constant_baseline', parallel['missing'])
        self.assertNotIn('constant_baseline', parallel)

        joined = summarize_learning_failure(FIXTURES/'mixed_pilot',
                                            diagnostic_run_dir=FIXTURES/'mixed_diagnostic')
        cond = joined['conditions']['parallel']
        self.assertEqual(cond['selected']['step'], 250)
        self.assertEqual(cond['final']['status'], 'evaluated')
        self.assertEqual(cond['final']['step'], 2000)
        self.assertAlmostEqual(cond['final']['train_cap8'], 0.940833330154419)
        self.assertAlmostEqual(cond['final']['id_cap8'], 0.17749999463558197)
        self.assertAlmostEqual(cond['final']['id_cap16'], 0.1550000011920929)
        self.assertNotIn('final.train_cap8', cond['missing'])
        self.assertIn('constant_baseline', cond['missing'])

    def test_rejects_mismatched_diagnostic_source_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/'bad_diag'
            shutil.copytree(FIXTURES/'mixed_diagnostic', bad)
            metrics = json.loads((bad/'metrics.json').read_text())
            metrics['source_run'] = 'totally-unrelated'
            (bad/'metrics.json').write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, 'source_run'):
                summarize_learning_failure(FIXTURES/'mixed_pilot', diagnostic_run_dir=bad)

    def test_rejects_baseline_without_training_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)/'bad_baseline'
            run_dir.mkdir()
            (run_dir/'run.json').write_text(json.dumps({'run_id': 'bad-baseline', 'status': 'ok'}))
            (run_dir/'metrics.json').write_text(json.dumps({
                'stage': 'retrieval',
                'conditions': {
                    'parallel': {
                        'selection': {'best_step': 1, 'best_loss': 1.0},
                        'selected_checkpoint_train_accuracy': 0.5,
                        'train_accuracy': 0.5,
                        'validation_id': {'accuracy_by_loop': [0.1] * 16},
                        'constant_baseline': {'class': 4, 'id_accuracy': 0.2},
                    }
                },
            }))
            result = summarize_learning_failure(run_dir)
            cond = result['conditions']['parallel']
            self.assertNotIn('constant_baseline', cond)
            self.assertIn('constant_baseline', cond['missing'])

    def test_rejects_contradictory_or_mismatched_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)/'hostile'
            run_dir.mkdir()
            (run_dir/'run.json').write_text(json.dumps({'run_id': 'hostile', 'status': 'ok'}))
            base = {
                'stage': 'retrieval',
                'conditions': {
                    'parallel': {
                        'selection': {'best_step': 1, 'best_loss': 1.0},
                        'selected_checkpoint_train_accuracy': 0.5,
                        'train_accuracy': 0.5,
                        'validation_id': {'accuracy_by_loop': [0.1] * 16},
                        'constant_baseline': {
                            'class': 0,
                            'id_accuracy': 0.99,
                            'selection': 'validation-selected, not training-selected',
                            'training_counts': [10, 0, 0, 0, 0, 1],
                        },
                    }
                },
            }
            (run_dir/'metrics.json').write_text(json.dumps(base))
            self.assertNotIn('constant_baseline', summarize_learning_failure(run_dir)['conditions']['parallel'])

            for selection in (
                'class selected not from training counts',
                'holdout-selected despite training counts',
                'dev-selected; training counts attached',
                'training heldout counts',
            ):
                base['conditions']['parallel']['constant_baseline'] = {
                    'class': 0,
                    'id_accuracy': 0.99,
                    'selection': selection,
                    'training_counts': [10, 0, 0, 0, 0, 1],
                }
                (run_dir/'metrics.json').write_text(json.dumps(base))
                self.assertNotIn('constant_baseline',
                                 summarize_learning_failure(run_dir)['conditions']['parallel'],
                                 msg=selection)

            base['conditions']['parallel']['constant_baseline'] = {
                'class': 0,
                'id_accuracy': 0.99,
                'selection': 'global training-answer counts; smallest class on ties',
                'training_counts': [1, 50, 2, 3, 4, 5],
            }
            (run_dir/'metrics.json').write_text(json.dumps(base))
            self.assertNotIn('constant_baseline', summarize_learning_failure(run_dir)['conditions']['parallel'])

            # Canonical selection + matching class is accepted.
            base['conditions']['parallel']['constant_baseline'] = {
                'class': 1,
                'id_accuracy': 0.2,
                'selection': 'global training-answer counts; smallest class on ties',
                'training_counts': [1, 50, 2, 3, 4, 5],
            }
            (run_dir/'metrics.json').write_text(json.dumps(base))
            self.assertEqual(summarize_learning_failure(run_dir)['conditions']['parallel']
                             ['constant_baseline']['class'], 1)

    def test_rejects_conflicting_diagnostic_source_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/'conflict'
            shutil.copytree(FIXTURES/'mixed_diagnostic', bad)
            (bad/'run.json').write_text(json.dumps({
                'run_id': 'fixture-mixed-diagnostic', 'status': 'ok', 'source_run': 'other-pilot'}))
            with self.assertRaisesRegex(ValueError, 'conflict'):
                summarize_learning_failure(FIXTURES/'mixed_pilot', diagnostic_run_dir=bad)

    def test_rejects_diagnostic_selected_step_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/'step_mismatch'
            shutil.copytree(FIXTURES/'mixed_diagnostic', bad)
            metrics = json.loads((bad/'metrics.json').read_text())
            metrics['conditions']['parallel']['selected']['step'] = 999
            (bad/'metrics.json').write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, 'selected step'):
                summarize_learning_failure(FIXTURES/'mixed_pilot', diagnostic_run_dir=bad)

    def test_does_not_invent_held_out_majority_baseline(self):
        result = summarize_learning_failure(FIXTURES/'mixed_pilot')
        for cond in result['conditions'].values():
            self.assertNotIn('constant_baseline', cond)
            self.assertIn('constant_baseline', cond['missing'])

    def test_rejects_unverified_manifest_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/'no_replay'
            shutil.copytree(FIXTURES/'mixed_diagnostic', bad)
            metrics = json.loads((bad/'metrics.json').read_text())
            metrics['manifest_replay_verified'] = False
            (bad/'metrics.json').write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, 'manifest_replay_verified'):
                summarize_learning_failure(FIXTURES/'mixed_pilot', diagnostic_run_dir=bad)

    def test_rejects_final_checkpoint_id_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp)/'final_mismatch'
            shutil.copytree(FIXTURES/'mixed_diagnostic', bad)
            metrics = json.loads((bad/'metrics.json').read_text())
            metrics['conditions']['parallel']['final']['checkpoint_id'] = 'wrong-final-hash'
            (bad/'metrics.json').write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, 'final checkpoint_id'):
                summarize_learning_failure(FIXTURES/'mixed_pilot', diagnostic_run_dir=bad)

    def test_rejects_missing_checkpoint_ids_on_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            pilot = Path(tmp)/'pilot'
            shutil.copytree(FIXTURES/'mixed_pilot', pilot)
            metrics = json.loads((pilot/'metrics.json').read_text())
            del metrics['conditions']['parallel']['last_checkpoint_id']
            (pilot/'metrics.json').write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, 'last_checkpoint_id|final checkpoint'):
                summarize_learning_failure(pilot, diagnostic_run_dir=FIXTURES/'mixed_diagnostic')

    def test_rejects_invalid_training_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)/'bad_counts'
            run_dir.mkdir()
            (run_dir/'run.json').write_text(json.dumps({'run_id': 'bad-counts', 'status': 'ok'}))
            base = {
                'stage': 'retrieval',
                'conditions': {
                    'parallel': {
                        'selection': {'best_step': 1, 'best_loss': 1.0},
                        'selected_checkpoint_train_accuracy': 0.5,
                        'train_accuracy': 0.5,
                        'validation_id': {'accuracy_by_loop': [0.1] * 16},
                        'constant_baseline': {
                            'class': 0,
                            'id_accuracy': 0.2,
                            'selection': 'global training-answer counts; smallest class on ties',
                            'training_counts': [10, 0, 0, 0, 0, 0],
                        },
                    }
                },
            }
            for counts in (
                [True, 0, 0, 0, 0, 0],
                [1.5, 0, 0, 0, 0, 0],
                [-1, 2, 0, 0, 0, 0],
                'not-a-list',
            ):
                base['conditions']['parallel']['constant_baseline']['training_counts'] = counts
                base['conditions']['parallel']['constant_baseline']['class'] = 0
                (run_dir/'metrics.json').write_text(json.dumps(base))
                cond = summarize_learning_failure(run_dir)['conditions']['parallel']
                self.assertNotIn('constant_baseline', cond, msg=repr(counts))
                self.assertIn('constant_baseline', cond['missing'], msg=repr(counts))


if __name__ == '__main__':
    unittest.main()

