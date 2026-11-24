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
    c = load_config(ROOT/'configs/smoke.yaml')
    c['data'].update(train_examples=32, validation_examples=12)
    c['training'].update(steps=2, batch_size=4)
    return c


class SequenceTests(unittest.TestCase):
    def test_finite_domains_disjoint_paired_labels_and_encoding(self):
        from src.sequence_diagnostic import build_bank, validate_bank, encode_sequence, decode_sequence, training_inputs, overfit_inputs
        from src.data.operators import TABLES, fold
        bank = build_bank(); validate_bank(bank)
        sets = {name: {tuple(s) for s in rows} for name, rows in bank['sequences'].items()}
        self.assertEqual({k: len(v) for k,v in sets.items()}, dict(train=1050, selection=252, confirmation=252, pseudo_ood=200))
        self.assertEqual(len(set.union(*sets.values())), sum(map(len, sets.values())))
        for name, rows in bank['sequences'].items():
            for i, seq in enumerate(rows):
                self.assertEqual(decode_sequence(encode_sequence(seq)), seq)
                for condition, table in TABLES.items():
                    if condition in bank['targets'][name]:
                        self.assertEqual(bank['targets'][name][condition][i], fold(seq,table))
        x,y = training_inputs(bank,'parallel')
        self.assertEqual(len(x),3456)
        self.assertEqual(torch.bincount((x==6).nonzero()[:,1]).tolist(), [0,864,864,864,864])
        x,y = overfit_inputs(bank,'parallel')
        self.assertEqual(len(x),64);self.assertEqual(len(torch.unique(x,dim=0)),64)
        self.assertEqual(torch.bincount((x==6).nonzero()[:,1]).tolist(), [0,6,18,20,20])
        bad=copy.deepcopy(bank);bad['targets']['train']['parallel'][0]=(bad['targets']['train']['parallel'][0]+1)%6
        with self.assertRaises(ValueError):validate_bank(bad)
        bad=copy.deepcopy(bank);bad['sequences']['selection'][0]=bank['sequences']['train'][0]
        with self.assertRaises(ValueError):validate_bank(bad)
        for seq in ([],[0]*7,[True],[6]):
            with self.assertRaises(ValueError):encode_sequence(seq)
        bad=encode_sequence([1,2]);bad[10]=0
        with self.assertRaises(ValueError):decode_sequence(bad)

    def test_guard_rejects_smoke_bypass_and_unfrozen_real_settings(self):
        from src.sequence_diagnostic import validate_config
        self.assertEqual(validate_config(small(),LEAD)['training']['device'],'cpu')
        for q in ({'phase':'prepare'},{'phase':'smoke','smoke_run':'x'},{'phase':'pilot'}):
            c=small();c['sequence']=q
            with self.assertRaises(ValueError):validate_config(c,LEAD)
        c=small();c['data']['train_depths']=[7]
        with self.assertRaises(ValueError):validate_config(c,LEAD)
        c=load_config(ROOT/'configs/sequence_prepare.yaml')
        with self.assertRaises(PermissionError):validate_config(c,'Tyler Davis')
        c['sequence']['phase']='pilot'
        with self.assertRaises(ValueError):validate_config(c,LEAD)
        c=load_config(ROOT/'configs/sequence_prepare.yaml');c['training']['learning_rate']=.02
        with self.assertRaises(ValueError):validate_config(c,LEAD)

    def test_cpu_queue_smoke_logs_both_conditions_without_heldout_inference(self):
        from scripts.run_queue import run_pending
        from src.sequence_diagnostic import verify_evidence
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            (root/'queue/test.yaml').write_text(yaml.safe_dump(dict(task='sequence_diagnostic',config='configs/smoke.yaml',owner=LEAD,purpose='test',expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=small()):result=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(result,{'done':1,'failed':0})
            path=next((root/'runs').iterdir());m=json.loads((path/'metrics.json').read_text())
            self.assertEqual(m['heldout_predictions'],0);self.assertFalse(m['preparation_gate_passed'])
            hashes=[]
            for condition in ('parallel','sequential'):
                for phase in ('overfit','calibrate'):
                    hashes.append(m['conditions'][condition][phase]['initial_parameter_hash'])
                row=m['conditions'][condition]['calibrate'];self.assertEqual(row['measured_steps'],2)
                self.assertEqual(row['seconds_per_step'],sum(row['step_seconds'])/2)
                t=torch.load(path/f'traces/{condition}-overfit.pt',weights_only=True)
                self.assertEqual(t['logits'].shape,(32,4,6));self.assertTrue(torch.isfinite(t['raw_halt_logits']).all())
            self.assertEqual(len(set(hashes)),1)
            verify_evidence(root,path.name,'smoke')
            (path/'checkpoints/parallel-overfit.pt').write_bytes(b'bad')
            with self.assertRaises(ValueError):verify_evidence(root,path.name,'smoke')

    def test_preflight_cache_rejects_changed_bank_and_sources(self):
        from src.sequence_diagnostic import run_sequence, verify_evidence
        c=load_config(ROOT/'configs/sequence_preflight.yaml')
        with tempfile.TemporaryDirectory() as tmp:
            with Run(c,'preflight fixture',LEAD,'unittest',root=tmp) as run:run_sequence(c,run,LEAD)
            self.assertEqual(run.metrics['model_executions'],0)
            verify_evidence(Path(tmp),run.run_id,'preflight')
            record=json.loads((run.path/'run.json').read_text());record['source_files']['src/models/recurrent.py']='bad'
            (run.path/'run.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError):verify_evidence(Path(tmp),run.run_id,'preflight')

    def test_failed_second_overfit_blocks_all_calibration_and_logs_failure(self):
        from src.sequence_diagnostic import run_sequence, build_bank
        c=load_config(ROOT/'configs/sequence_prepare.yaml')
        with tempfile.TemporaryDirectory() as tmp, patch('src.sequence_diagnostic.require_training_machine'), patch('src.sequence_diagnostic.preparation_inputs',return_value=build_bank()), patch('src.sequence_diagnostic.select_device',return_value=torch.device('cpu')), patch('src.sequence_diagnostic.fit_tiny',side_effect=[{'train_accuracy':1.},{'train_accuracy':.5}]), patch('src.sequence_diagnostic.calibrate_arm') as calibrate:
            with self.assertRaisesRegex(RuntimeError,'overfit'):
                with Run(c,'failure fixture',LEAD,'unittest',root=tmp) as run:run_sequence(c,run,LEAD)
            calibrate.assert_not_called();self.assertEqual(run.record['status'],'failed')
            self.assertFalse(run.metrics['preparation_gate_passed'])

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS unavailable')
    def test_mps_sequence_has_finite_gradients(self):
        from src.sequence_diagnostic import encode_sequence
        from src.serialization import build_model
        c=small();model=build_model(c,'mps')
        x=torch.tensor([encode_sequence([1,2]),encode_sequence([3,4,5])],device='mps')
        logits,raw=model.rollout(x,2)
        torch.nn.functional.cross_entropy(logits[:,-1],torch.tensor([0,1],device='mps')).backward()
        self.assertTrue(torch.isfinite(logits).all());self.assertTrue(torch.isfinite(raw).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
