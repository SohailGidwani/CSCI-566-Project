import tempfile
from pathlib import Path
import unittest

from scripts.calibrate import calibrate
from src.runtime import Run, load_config


class CalibrationTests(unittest.TestCase):
    def test_short_cpu_measurement_counts_only_measured_steps(self):
        cfg = load_config('configs/smoke.yaml')
        cfg['training'].update(steps=2, warmup_steps=1, fixed_horizon=2, batch_size=2, device='cpu')
        with tempfile.TemporaryDirectory() as tmp:
            with Run(cfg, 'calibration test', 'CI smoke', 'unittest', root=Path(tmp), member='CI smoke') as run:
                calibrate(cfg, run, 'CI smoke')
                self.assertEqual(run.metrics['measured_steps'], 2)
                self.assertEqual(run.metrics['warmup_steps'], 1)
                self.assertGreater(run.metrics['seconds_per_step'], 0)
                self.assertEqual(run.metrics['executed_block_evaluations_per_measured_step'], 4)
