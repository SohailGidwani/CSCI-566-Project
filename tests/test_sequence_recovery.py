import copy
from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml
from src.runtime import ROOT,LEAD,Run,load_config,digest
from src.sequence_diagnostic import build_bank


def small():
    c=load_config(ROOT/'configs/smoke.yaml')
    c['data'].update(train_examples=32,validation_examples=12)
    c['training'].update(steps=2,batch_size=4)
    return c


class PreparationDate(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 11, 24, 12, tzinfo=tz)


@patch('src.sequence_recovery.datetime', PreparationDate)
class RecoveryTests(unittest.TestCase):
    def test_frozen_settings_hardware_and_smoke_cannot_activate_real_phase(self):
        from src.sequence_recovery import validate_config
        self.assertEqual(validate_config(small(),LEAD)['training']['device'],'cpu')
        c=load_config(ROOT/'configs/sequence_mask_prepare.yaml')
        with self.assertRaises(PermissionError):validate_config(c,'Tyler Davis')
        with patch('src.sequence_recovery.require_training_machine') as check:
            validate_config(c,LEAD);check.assert_called_once_with(LEAD)
        for section,key,value in (('training','learning_rate',.02),('recovery','phase','pilot'),('data','train_depths',[7]),('model','width',256)):
            bad=copy.deepcopy(c);bad[section][key]=value
            with self.assertRaises(ValueError):validate_config(bad,LEAD)
        for q in ({'phase':'prepare'},{'phase':'smoke','smoke_run':'x'}):
            c=small();c['recovery']=q
            with self.assertRaises(ValueError):validate_config(c,LEAD)

    def test_historical_records_are_pinned_not_accepted_by_declared_metrics(self):
        from src.sequence_recovery import historical_inputs,HISTORY
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rid in HISTORY:
                p=root/'runs'/rid;p.mkdir(parents=True)
                (p/'run.json').write_text('{}');(p/'metrics.json').write_text('{}')
            with self.assertRaises(ValueError):historical_inputs(root)

    def test_queue_cpu_smoke_preserves_pairs_fresh_initialization_and_rejects_corruption(self):
        from scripts.run_queue import run_pending
        from src.sequence_recovery import verify_evidence
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            request=dict(task='sequence_recovery',config='configs/smoke.yaml',purpose='test',owner=LEAD,expected_wall_time='seconds')
            (root/'queue/smoke.yaml').write_text(yaml.safe_dump(request))
            with patch('scripts.run_queue.load_config',return_value=small()):totals=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(totals,{'done':1,'failed':0})
            p=next((root/'runs').iterdir());m=json.loads((p/'metrics.json').read_text())
            self.assertEqual(m['heldout_predictions'],0);self.assertFalse(m['preparation_gate_passed'])
            self.assertEqual(len({row['initial_parameter_hash'] for phases in m['conditions'].values() for row in phases.values()}),1)
            for name in ('parallel','sequential'):
                row=m['conditions'][name]['calibrate']
                self.assertEqual(row['measured_steps'],2);self.assertEqual(row['warmup_steps'],1)
                self.assertEqual(row['seconds_per_step'],sum(row['step_seconds'])/2)
                t=torch.load(p/f'traces/{name}-overfit.pt',weights_only=True)
                self.assertEqual(t['logits'].shape,(32,4,6));self.assertTrue(torch.isfinite(t['raw_halt_logits']).all())
            verify_evidence(root,p.name,'smoke')
            trace_path=p/'traces/parallel-overfit.pt';original=trace_path.read_bytes();trace_path.write_bytes(b'bad')
            with self.assertRaises(ValueError):verify_evidence(root,p.name,'smoke')
            trace_path.write_bytes(original)
            cp=p/'checkpoints/parallel-calibration.pt';cp.write_bytes(b'bad')
            with self.assertRaises(ValueError):verify_evidence(root,p.name,'smoke')

    def test_preflight_and_cache_verify_labels_sources_and_bank_hash(self):
        from src.sequence_recovery import run_recovery,verify_evidence
        c=load_config(ROOT/'configs/sequence_mask_preflight.yaml')
        with tempfile.TemporaryDirectory() as tmp,patch('src.sequence_recovery.historical_inputs',return_value=(build_bank(),{})):
            with Run(c,'test',LEAD,'unittest',root=tmp) as run:run_recovery(c,run,LEAD)
            self.assertEqual(run.metrics['model_executions'],0)
            verify_evidence(Path(tmp),run.run_id,'preflight')
            p=run.path/'bank.pt';original=p.read_bytes();p.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):verify_evidence(Path(tmp),run.run_id,'preflight')
            p.write_bytes(original)
            record=json.loads((run.path/'run.json').read_text());record['source_files']['src/models/masked_sequence.py']='bad'
            (run.path/'run.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):verify_evidence(Path(tmp),run.run_id,'preflight')

    def test_first_or_second_failed_overfit_blocks_every_calibration(self):
        from src.sequence_recovery import run_recovery
        from src.models.masked_sequence import MaskedSequenceTransformer
        c=load_config(ROOT/'configs/sequence_mask_prepare.yaml');bank=build_bank()
        # The gate fixture must not require the Mac-specific production initialization.
        def fixture_model(config,device):
            return MaskedSequenceTransformer(32,4,128,0.).to(device)
        for results in ([{'train_accuracy':.5}],[{'train_accuracy':1.},{'train_accuracy':.5}]):
            with self.subTest(results=results),tempfile.TemporaryDirectory() as tmp,patch('src.sequence_recovery.require_training_machine'),patch('src.sequence_recovery.preparation_inputs',return_value=bank),patch('src.sequence_recovery.model_for',side_effect=fixture_model),patch('src.sequence_recovery.select_device',return_value=torch.device('cpu')),patch('src.sequence_recovery.fit_tiny',side_effect=results) as fit,patch('src.sequence_recovery.calibrate_arm') as cal:
                with self.assertRaisesRegex(RuntimeError,'overfit'):
                    with Run(c,'failure',LEAD,'unittest',root=tmp) as run:run_recovery(c,run,LEAD)
                cal.assert_not_called();self.assertEqual(fit.call_count,len(results))
                self.assertEqual(run.record['status'],'failed');self.assertFalse(run.metrics['preparation_gate_passed'])

    def test_fresh_real_initialization_must_equal_historical_038(self):
        from src.sequence_recovery import model_for
        c=load_config(ROOT/'configs/sequence_mask_prepare.yaml')
        with patch('src.sequence_recovery.HISTORICAL_INITIAL','wrong'):
            with self.assertRaisesRegex(ValueError,'initialization'):model_for(c,'cpu')

    def test_real_preparation_cannot_start_after_frozen_cutoff(self):
        from src.sequence_recovery import validate_config
        class LateDate(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 11, 27, 12, tzinfo=tz)
        c=load_config(ROOT/'configs/sequence_mask_prepare.yaml')
        with patch('src.sequence_recovery.require_training_machine'),patch('src.sequence_recovery.datetime',LateDate):
            with self.assertRaisesRegex(RuntimeError,'cutoff'):validate_config(c,LEAD)

    def test_failure_gates_do_not_depend_on_historical_machine_initialization(self):
        # CI can have a different native initialization hash; these fixtures test control flow only.
        with patch('src.sequence_recovery.HISTORICAL_INITIAL','different-platform-initialization'):
            self.test_first_or_second_failed_overfit_blocks_every_calibration()
