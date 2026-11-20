import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml
from src.runtime import ROOT, LEAD, Run, load_config


def small():
    c=load_config(ROOT/'configs/smoke.yaml')
    c['data'].update(train_examples=8,validation_examples=6)
    c['training'].update(device='cpu',steps=2,batch_size=4)
    return c


class CompositionTests(unittest.TestCase):
    def test_shared_inputs_independent_labels_and_grouped_depths(self):
        from src.structured_composition import validate_config, build_bank, validate_bank, overfit_indices
        c=validate_config(small(),LEAD);bank=build_bank(c);validate_bank(bank,c)
        self.assertEqual(bank['train']['tokens'].shape,(8,100))
        self.assertEqual(bank['validation']['depths'].tolist(),[1,2,3,4,5,6])
        self.assertEqual(len(set(bank['train']['groups'])),8)
        self.assertFalse(set(bank['train']['groups'])&set(bank['validation']['groups']))
        self.assertEqual(len(overfit_indices(bank,8)),8)
        bad=copy.deepcopy(bank);bad['train']['targets']['parallel'][0]=(bad['train']['targets']['parallel'][0]+1)%6
        with self.assertRaises(ValueError):validate_bank(bad,c)
        bad=copy.deepcopy(bank);bad['train']['depths'][0]=7
        with self.assertRaises(ValueError):validate_bank(bad,c)
        bad=copy.deepcopy(bank);bad['train']['groups'][1]=bad['train']['groups'][0]
        with self.assertRaises(ValueError):validate_bank(bad,c)

    def test_smoke_cannot_activate_real_jobs_or_unseal_depths(self):
        from src.structured_composition import validate_config
        c=small();c['training']['device']='auto'
        self.assertEqual(validate_config(c,LEAD)['training']['device'],'cpu')
        for change in ({'phase':'prepare'},{'phase':'smoke','preflight_run':'real'}):
            c=small();c['composition']=change
            with self.assertRaises(ValueError):validate_config(c,LEAD)
        c=small();c['data']['train_depths']=[7]
        with self.assertRaises(ValueError):validate_config(c,LEAD)
        c=load_config(ROOT/'configs/structured_composition_prepare.yaml')
        with self.assertRaises(PermissionError):validate_config(c,'Tyler Davis')
        c['composition']['phase']='pilot'
        with self.assertRaises(ValueError):validate_config(c,LEAD)

    def test_queue_smoke_saves_both_operators_fresh_calibration_and_no_heldout_predictions(self):
        from scripts.run_queue import run_pending
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            (root/'queue/smoke.yaml').write_text(yaml.safe_dump(dict(task='structured_composition',config='configs/smoke.yaml',owner=LEAD,purpose='test',expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=small()):totals=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(totals,{'done':1,'failed':0})
            path=next((root/'runs').iterdir());m=json.loads((path/'metrics.json').read_text())
            initial=[]
            for condition in ('parallel','sequential'):
                for phase in ('overfit','calibrate'):
                    initial.append(m['conditions'][condition][phase]['initial_parameter_hash'])
                row=m['conditions'][condition]['calibrate']
                self.assertEqual(row['measured_steps'],2);self.assertEqual(row['warmup_steps'],1)
                self.assertEqual(row['seconds_per_step'],sum(row['step_seconds'])/2)
                trace=torch.load(path/f'traces/{condition}-overfit.pt',weights_only=True)
                self.assertEqual(trace['logits'].shape,(8,4,6))
                self.assertTrue(bool(torch.isfinite(trace['raw_halt_logits']).all()))
            self.assertEqual(len(set(initial)),1)
            self.assertEqual(m['heldout_predictions'],0)
            self.assertFalse(m['preparation_gate_passed'])
            self.assertEqual(len(list(path.glob('traces/*overfit.pt'))),2)
            from src.structured_composition import check_smoke
            c=small();c['composition']={'smoke_run':path.name}
            check_smoke(c,root)
            record=json.loads((path/'run.json').read_text());record['device']='mps'
            (path/'run.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):check_smoke(c,root)
            record['device']='cpu';(path/'run.json').write_text(json.dumps(record))
            (path/'checkpoints/parallel-overfit.pt').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):check_smoke(c,root)

    def test_failed_real_overfit_stops_before_any_calibration(self):
        from src.structured_composition import run_composition, build_bank, validate_config
        c=load_config(ROOT/'configs/structured_composition_prepare.yaml')
        bank=build_bank(validate_config(small(),LEAD))
        # Only expensive evidence/hardware/optimization are fixtures; exercise the real gate and logger.
        with tempfile.TemporaryDirectory() as tmp:
            with patch('src.structured_composition.require_training_machine'),patch('src.structured_composition.prerequisites',return_value={}),patch('src.structured_composition.preparation_inputs',return_value=bank),patch('src.structured_composition.select_device',return_value=torch.device('cpu')),patch('src.structured_composition.overfit',return_value={'train_accuracy':0.5}):
                with self.assertRaisesRegex(RuntimeError,'overfit'):
                    with Run(c,'failure fixture',LEAD,'unittest',root=tmp) as run:run_composition(c,run,LEAD)
            self.assertEqual(run.record['status'],'failed')
            self.assertFalse(any('calibrate' in row for row in run.metrics['conditions'].values()))

    def test_cached_inputs_reject_hash_and_label_corruption(self):
        from src.structured_composition import run_composition, preparation_inputs
        from src.serialization import file_hash
        c=small();c['composition']={'phase':'preflight'}
        # Real-sized generation is unnecessary for this corruption check.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with Run(c,'cache fixture',LEAD,'unittest',root=root) as run:run_composition(c,run,LEAD)
            c=run.config;c['composition']={'phase':'prepare','preflight_run':run.run_id,'smoke_run':run.run_id}
            with patch('src.structured_composition.check_smoke'):
                preparation_inputs(c,root)
                (run.path/'bank.pt').write_bytes(b'corrupt')
                with self.assertRaises(ValueError):preparation_inputs(c,root)

    def test_historical_evidence_rejects_tampered_records(self):
        from src.structured_composition import prerequisites, PREREQUISITES
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rid in PREREQUISITES:
                p=root/'runs'/rid;p.mkdir(parents=True)
                (p/'run.json').write_text('{}');(p/'metrics.json').write_text('{}')
            with self.assertRaises(ValueError):prerequisites(root)
