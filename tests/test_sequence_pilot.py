import copy
from datetime import datetime
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml
from src.runtime import ROOT,LEAD,Run,load_config


def small():
    c=load_config(ROOT/'configs/smoke.yaml');c['data'].update(train_examples=32,validation_examples=12)
    c['training'].update(steps=3,batch_size=4,check_every=1)
    return c


class BeforeCutoff(datetime):
    @classmethod
    def now(cls,tz=None):return datetime(2026,11,24,13,tzinfo=tz)


@patch('src.sequence_pilot.datetime',BeforeCutoff)
class SequencePilotTests(unittest.TestCase):
    def test_measured_budget_rounding_bounds_and_invalid_times(self):
        from src.sequence_pilot import resolve_solver_budget
        self.assertEqual(resolve_solver_budget({'parallel':.06605679533467627,'sequential':.0655916212494485}),8000)
        self.assertEqual(resolve_solver_budget({'parallel':.13,'sequential':.13}),4500)
        for values in ({'parallel':float('nan'),'sequential':.1},{'parallel':0.,'sequential':.1},{'parallel':.5,'sequential':.5},{'parallel':.1}):
            with self.assertRaises(ValueError):resolve_solver_budget(values)

    def test_opportunity_all_one_loop_fails_one_vs_three_passes_and_wrong_late_flips(self):
        from src.sequence_pilot import summarize_opportunity
        y=torch.zeros(20,dtype=torch.long);lengths=torch.tensor([3]*10+[4]*10)
        logits=torch.full((20,16,6),-2.);logits[:,:,0]=2.
        self.assertFalse(summarize_opportunity(logits,y,lengths)['gate_passed'])
        logits[10:,:2,0]=-2.;logits[10:,:2,1]=2.
        row=summarize_opportunity(logits,y,lengths)
        self.assertTrue(row['gate_passed']);self.assertEqual(row['best_fixed_steps'],3);self.assertEqual(row['oracle_mean_steps'],2.)
        logits[0,-1,0]=-2.;logits[0,-1,1]=2.
        row=summarize_opportunity(logits,y,lengths)
        self.assertEqual(row['earliest_stable_steps'][0],16);self.assertFalse(row['stable_correct'][0])
        for x in (logits[:,:8],logits*float('nan')):
            with self.assertRaises(ValueError):summarize_opportunity(x,y,lengths)

    def test_macro_selection_weights_lengths_equally_and_reports_trace_execution(self):
        from src.sequence_pilot import summarize,selection_stats
        y=torch.tensor([0,1,1,1]);lengths=torch.tensor([3,4,4,4]);x=torch.zeros(4,16,6)
        x[0,:,0]=-3.;x[1:,:,1]=3.
        row=summarize(x,y,lengths)
        self.assertAlmostEqual(row['macro_ce_by_loop'][7],sum(v['cross_entropy_by_loop'][7] for v in row['by_length'].values())/2)
        self.assertNotAlmostEqual(row['macro_ce_by_loop'][7],row['cross_entropy_by_loop'][7])
        self.assertEqual(row['trace_executed_loops'],16);self.assertEqual(row['trace_block_evaluations'],64)

    def test_smoke_never_predicts_real_heldout_strings(self):
        from src.sequence_pilot import make_inputs,validate_config
        from src.sequence_diagnostic import build_bank,decode_sequence
        bank=build_bank();data=make_inputs(validate_config(small(),LEAD),bank)
        training={tuple(s) for s in bank['sequences']['train']}
        held={tuple(s) for k,rows in bank['sequences'].items() if k!='train' for s in rows}
        for pool in data.values():
            for row in pool['tokens']:
                seq=tuple(decode_sequence(row.tolist()));self.assertIn(seq,training);self.assertNotIn(seq,held)

    def test_guard_rejects_bad_prerequisite_budget_smoke_and_hardware(self):
        from src.sequence_pilot import validate_config,preparation
        c=load_config(ROOT/'configs/sequence_mask_pilot.yaml')
        with self.assertRaises(PermissionError):validate_config(c,'Tyler Davis')
        bad=copy.deepcopy(c);bad['training']['steps']=7750
        with self.assertRaises(ValueError):validate_config(bad,LEAD)
        for q in ({'phase':'pilot'},{'phase':'smoke','prepare_run':'real'}):
            bad=small();bad['pilot']=q
            with self.assertRaises(ValueError):validate_config(bad,LEAD)
        bad=small();bad['data']['train_depths']=[7]
        with self.assertRaises(ValueError):validate_config(bad,LEAD)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'runs/20261124-121455-5cfff76c';p.mkdir(parents=True)
            (p/'run.json').write_text('{}');(p/'metrics.json').write_text('{}')
            with self.assertRaises(ValueError):preparation(Path(tmp))

    def test_queue_smoke_saves_selected_final_and_no_confirmation(self):
        from scripts.run_queue import run_pending
        from src.sequence_pilot import check_smoke
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            (root/'queue/test.yaml').write_text(yaml.safe_dump(dict(task='sequence_pilot',config='configs/smoke.yaml',purpose='test',owner=LEAD,expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=small()):totals=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(totals,{'done':1,'failed':0})
            p=next((root/'runs').iterdir());m=json.loads((p/'metrics.json').read_text())
            self.assertFalse(m['candidate_gate_passed']);self.assertEqual(m['confirmation_predictions'],0)
            self.assertEqual(len(list(p.glob('checkpoints/*.pt'))),4);self.assertEqual(len(list(p.glob('traces/*-selection.pt'))),4)
            for condition in ('parallel','sequential'):
                self.assertEqual(m['conditions'][condition]['steps'],3)
                cp=torch.load(p/f'checkpoints/{condition}-selected.pt',weights_only=True)
                self.assertEqual(cp['steps'],m['conditions'][condition]['selected_step'])
                self.assertEqual(len(m['conditions'][condition]['progress']),3)
            c=small();c['pilot']={'smoke_run':p.name};check_smoke(c,root)
            (p/'traces/parallel-selected-selection.pt').write_bytes(b'bad')
            with self.assertRaises(ValueError):check_smoke(c,root)

    def test_selection_uses_macro_ce_and_earliest_tie_final_kept(self):
        from src.sequence_pilot import fit,make_inputs,validate_config
        from src.sequence_diagnostic import build_bank
        c=validate_config(small(),LEAD);data=make_inputs(c,build_bank())
        stats=[{'macro_ce':v,'pooled_ce':2-v,'by_length':{'3':{'accuracy':.5},'4':{'accuracy':.5}}} for v in (1.,.5,.5)]
        def fake_train(model,tokens,targets,**kw):
            for i in range(1,4):kw['callback']({'step':i,'loss':1.,'validation_loss':float(i),'validation_accuracy':.5})
            return dict(steps=3,loss_history=[1.]*3,horizon_history=[1,2,3],checks=[],training_seconds=.1,index_rng_state=torch.Generator().get_state(),horizon_rng_state=(1,))
        with tempfile.TemporaryDirectory() as tmp,patch('src.sequence_pilot.train_steps',side_effect=fake_train),patch('src.sequence_pilot.selection_stats',side_effect=stats):
            with Run(c,'fixture',LEAD,'unittest',root=tmp) as run:
                for name in ('checkpoints','traces'):(run.path/name).mkdir()
                run.metrics.update(conditions={},bank_sha256='fixture')
                fit(c,data,'parallel',run,torch.device('cpu'))
            self.assertEqual(run.metrics['conditions']['parallel']['selected_step'],2)
            self.assertEqual(torch.load(run.path/'checkpoints/parallel-final.pt',weights_only=True)['steps'],3)

    def test_learning_gate_requires_both_depths_training_fit_and_last_four_stability(self):
        from src.sequence_pilot import learning_passes
        row=dict(selected=dict(selection=dict(by_length={str(k):dict(accuracy_by_loop=[.95]*16) for k in (3,4)}),
                train=dict(by_length={str(k):dict(accuracy_by_loop=[.99]*16) for k in range(1,5)})),
            progress=[dict(selection_by_length={str(k):dict(accuracy=.95) for k in (3,4)}) for _ in range(4)])
        self.assertTrue(learning_passes(row))
        for mode in ('selection','training','recent','stability','too_few'):
            bad=copy.deepcopy(row)
            if mode=='selection':bad['selected']['selection']['by_length']['3']['accuracy_by_loop'][7]=.89
            if mode=='training':bad['selected']['train']['by_length']['1']['accuracy_by_loop'][7]=.97
            if mode=='recent':bad['progress'][0]['selection_by_length']['4']['accuracy']=.89
            if mode=='stability':bad['progress'][0]['selection_by_length']['4']['accuracy']=.92
            if mode=='too_few':bad['progress']=bad['progress'][:3]
            with self.subTest(mode=mode):self.assertFalse(learning_passes(bad))

    def test_near_cutoff_or_exhausted_budget_stops_before_new_work(self):
        from src.sequence_pilot import guard_work
        run=SimpleNamespace(started=time.perf_counter(),metrics=dict(prior_real_study_wall_seconds=77.31729116593488))
        guard_work(run,1316.5)
        class NearCutoff(datetime):
            @classmethod
            def now(cls,tz=None):return datetime(2026,11,27,11,59,tzinfo=tz)
        with patch('src.sequence_pilot.datetime',NearCutoff):
            with self.assertRaisesRegex(RuntimeError,'cutoff'):guard_work(run,1316.5)
        run.started=time.perf_counter()-5400
        with self.assertRaisesRegex(RuntimeError,'budget'):guard_work(run,0.)
