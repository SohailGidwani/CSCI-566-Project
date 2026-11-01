"""plot_run must draw only logged measured metrics; missing fields raise or annotate."""
import json
import tempfile
import unittest
from pathlib import Path

from src.plots import plot_run

FIXTURES = Path(__file__).resolve().parent/'fixtures'


class PlotRunTests(unittest.TestCase):
    def test_retrieval_writes_bars_curves_and_csv(self):
        run_dir = FIXTURES/'retrieval'
        self.assertTrue((run_dir/'metrics.json').is_file())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            written = plot_run(run_dir, out)
            names = {path.name for path in written}
            self.assertIn('selected_final_baseline_bars.png', names)
            self.assertIn('accuracy_by_loop.png', names)
            self.assertIn('summary.csv', names)
            for name in ('selected_final_baseline_bars.png', 'accuracy_by_loop.png'):
                self.assertGreater((out/name).stat().st_size, 0)
            text = (out/'summary.csv').read_text()
            self.assertIn('parallel selected train cap8', text)
            self.assertIn('0.28333333134651184', text)
            self.assertIn('parallel final train cap8', text)
            self.assertIn('0.8799999952316284', text)
            self.assertIn('parallel constant baseline ID', text)
            self.assertIn('0.20250000059604645', text)
            self.assertIn('parallel selected ID loop8', text)
            self.assertNotIn('selected validation', text)
            # final_minibatch_loss must not appear as a plotted accuracy value.
            self.assertNotIn('0.312523752450943', text)
            self.assertTrue((out/'missing_fields.txt').is_file())  # final.id_cap16 annotated

    def test_dedupes_validation_alias_curves(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)/'dup'
            run_dir.mkdir()
            loops = [0.1 + 0.01 * i for i in range(16)]
            (run_dir/'run.json').write_text(json.dumps({'run_id': 'dup', 'status': 'ok'}))
            (run_dir/'metrics.json').write_text(json.dumps({
                'stage': 'pilot',
                'conditions': {
                    'parallel': {
                        'selection': {'best_step': 1, 'best_loss': 1.2},
                        'selected_checkpoint_train_accuracy': 0.3,
                        'train_accuracy': 0.3,
                        'training_accuracy_by_loop': loops[:8],
                        'validation_id': {'accuracy_by_loop': loops},
                        'validation': {'accuracy_by_loop': list(loops)},
                        'constant_baseline': {
                            'class': 0,
                            'id_accuracy': 0.2,
                            'selection': 'global training-answer counts; smallest class on ties',
                            'training_counts': [1, 0, 0, 0, 0, 0],
                        },
                    }
                },
            }))
            out = Path(tmp)/'figs'
            plot_run(run_dir, out)
            lines = (out/'summary.csv').read_text().splitlines()
            id_loop1 = [line for line in lines if line.startswith('parallel selected ID loop1,')]
            self.assertEqual(len(id_loop1), 1)
            self.assertFalse(any('selected validation' in line for line in lines))

    def test_data10k_writes_missing_fields_without_final_bar(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            written = plot_run(FIXTURES/'data10k', out)
            names = {path.name for path in written}
            self.assertIn('missing_fields.txt', names)
            text = (out/'summary.csv').read_text()
            self.assertIn('selected ID cap8', text)
            self.assertNotIn('final train cap8', text)
            self.assertNotIn('final ID cap8', text)

    def test_mixed_pilot_with_diagnostic_includes_final_bars(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plot_run(FIXTURES/'mixed_pilot', out, diagnostic_run_dir=FIXTURES/'mixed_diagnostic')
            text = (out/'summary.csv').read_text()
            self.assertIn('parallel final train cap8', text)
            self.assertIn('0.940833330154419', text)

    def test_missing_measured_fields_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)/'empty_run'
            run_dir.mkdir()
            (run_dir/'run.json').write_text(json.dumps({'run_id': 'empty'}))
            (run_dir/'metrics.json').write_text(json.dumps({
                'stage': 'retrieval',
                'conditions': {
                    'parallel': {
                        'final_minibatch_loss': 0.5,
                        'steps': 10,
                    }
                },
            }))
            out = Path(tmp)/'figures'
            with self.assertRaisesRegex(ValueError, 'nothing plottable'):
                plot_run(run_dir, out)

    def test_missing_metrics_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)/'no_metrics'
            run_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                plot_run(run_dir, Path(tmp)/'out')


if __name__ == '__main__':
    unittest.main()
