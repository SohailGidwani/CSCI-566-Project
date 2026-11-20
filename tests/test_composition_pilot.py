import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml
from src.runtime import ROOT, LEAD, Run, load_config
from tests.test_structured_composition import small


class CompositionPilotTests(unittest.TestCase):
    def test_budget_hardware_and_smoke_phase_guards(self):
        from src.composition_pilot import validate_config
        c=load_config(ROOT/'configs/composition_pilot.yaml')
        for key,value in (('steps',2001),('check_every',50),('learning_rate',.003),('fixed_horizon',4)):
            bad=copy.deepcopy(c);bad['training'][key]=value
            with self.assertRaises(ValueError):validate_config(bad,LEAD)
        with self.assertRaises(PermissionError):validate_config(c,'Tyler Davis')
        bad=small();bad['composition']={'phase':'pilot'}
        with self.assertRaises(ValueError):validate_config(bad,LEAD)

    def test_smoke_families_do_not_reuse_real_pilot_inputs(self):
        from src.composition_pilot import smoke_inputs, validate_config
        from src.structured_composition import build_bank
        c=validate_config(small(),LEAD)
        real_prefix=build_bank(c)
        with tempfile.TemporaryDirectory() as tmp:
            bank=smoke_inputs(c,Path(tmp))
        for pool in ('train','validation'):
            self.assertFalse(set(bank[pool]['groups'])&set(real_prefix[pool]['groups']))

    def test_id_selection_never_sees_pseudo_ood(self):
        from src.composition_pilot import selection_inputs
        data={'tokens':torch.arange(600).reshape(6,100),'targets':{'parallel':torch.arange(6)},'depths':torch.arange(1,7)}
        x,y=selection_inputs(data,'parallel')
        self.assertEqual(x.shape,(4,100));self.assertEqual(y.tolist(),[0,1,2,3])
        data['targets']['parallel'][4:]=99
        self.assertTrue(torch.equal(y,selection_inputs(data,'parallel')[1]))

    def test_per_depth_metrics_and_gate_do_not_hide_composition_failure(self):
        from src.composition_pilot import summarize_depths, candidate_passes
        y=torch.tensor([0,1,2,3,4,5]);z=torch.full((6,16,6),-5.);z[torch.arange(6),:,y]=5.
        row=summarize_depths(z,y,torch.arange(1,7))
        self.assertEqual(row['by_depth']['6']['loops']['16']['accuracy'],1.)
        self.assertEqual(row['composition_2_4']['loops']['8']['correct'],3)
        arms={k:{'selected':{'validation_id':copy.deepcopy(row)}} for k in ('parallel','sequential')}
        self.assertTrue(candidate_passes(arms))
        arms['sequential']['selected']['validation_id']['by_depth']['2']['loops']['8']['accuracy']=.89
        self.assertFalse(candidate_passes(arms))
        with self.assertRaises(ValueError):summarize_depths(z,y,torch.tensor([1,2,3,4,5,7]))

    def test_queue_smoke_keeps_checkpoint_roles_and_matched_histories(self):
        from scripts.run_queue import run_pending
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            (root/'queue/smoke.yaml').write_text(yaml.safe_dump(dict(task='composition_pilot',config='configs/smoke.yaml',owner=LEAD,purpose='test',expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=small()):totals=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(totals,{'done':1,'failed':0})
            p=next((root/'runs').iterdir());m=json.loads((p/'metrics.json').read_text());r=json.loads((p/'run.json').read_text())
            self.assertEqual(r['device'],'cpu');self.assertFalse(m['candidate_gate_passed'])
            from src.structured_composition import build_bank, validate_config
            real_prefix=build_bank(validate_config(small(),LEAD))
            saved=torch.load(p/'bank.pt',weights_only=True)
            for pool in ('train','validation'):
                self.assertFalse(set(saved[pool]['groups'])&set(real_prefix[pool]['groups']))
            for condition,arm in m['conditions'].items():
                self.assertEqual(arm['steps'],2)
                self.assertEqual(arm['selected_step'],min(arm['progress'],key=lambda v:v['validation_loss'])['step'])
                self.assertEqual(arm['progress'][0]['validation_examples'],4)
                self.assertEqual(sum(arm['constant_baseline']['training_counts']),8)
                for role in ('selected','final'):
                    self.assertEqual(arm[role]['validation_id']['examples'],4)
                    self.assertEqual(arm[role]['pseudo_ood']['examples'],2)
                    self.assertEqual(arm[role]['pseudo_ood']['split'],'pseudo-OOD5–6')
                    self.assertEqual(arm[role]['validation_id']['split'],'ID1–4')
                    cp=torch.load(p/f'checkpoints/{condition}-{role}.pt',weights_only=True)
                    self.assertEqual(cp['steps'],arm[role]['step'])
                    trace=torch.load(p/f'traces/{condition}-{role}-validation_id.pt',weights_only=True)
                    self.assertEqual(trace['logits'].shape,(4,16,6))
                    self.assertTrue(torch.isfinite(trace['raw_halt_logits']).all())
            for field in ('initial_parameter_hash','horizon_sequence_sha256','index_rng_state_sha256'):
                self.assertEqual(m['conditions']['parallel'][field],m['conditions']['sequential'][field])

    def test_corrupted_preparation_stops_before_training(self):
        from src.composition_pilot import run_pilot, preparation
        c=load_config(ROOT/'configs/composition_pilot.yaml')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'runs/20261120-114700-e2eb96c5';folder.mkdir(parents=True)
            (folder/'run.json').write_text('{}');(folder/'metrics.json').write_text('{}')
            with self.assertRaises(ValueError):preparation(c,root)
            with patch('src.composition_pilot.require_training_machine'),patch('src.composition_pilot.fit',side_effect=AssertionError('training reached')):
                with self.assertRaises(ValueError):
                    with Run(c,'failed gate fixture',LEAD,'unittest',root=root) as run:run_pilot(c,run,LEAD)
            self.assertEqual(run.record['status'],'failed')
