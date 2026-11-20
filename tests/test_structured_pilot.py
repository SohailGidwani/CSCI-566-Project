import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import yaml
from src.runtime import ROOT, LEAD, Run, load_config, digest
from tests.test_structured import cfg_small


class StructuredPilotTests(unittest.TestCase):
    def test_frozen_budget_and_no_real_smoke_escape(self):
        from src.structured_pilot import validate_config
        c=load_config(ROOT/'configs/structured_pilot.yaml')
        for key,value in (('steps',2001),('check_every',50),('learning_rate',.003)):
            bad=copy.deepcopy(c);bad['training'][key]=value
            with self.assertRaises(ValueError):validate_config(bad,LEAD)
        bad=copy.deepcopy(c);bad['structured']['budget_frozen']=False
        with self.assertRaises(ValueError):validate_config(bad,LEAD)
        with self.assertRaises(PermissionError):validate_config(c,'Tyler Davis')
        bad=cfg_small();bad['structured']=dict(phase='pilot',prepare_run='real')
        with self.assertRaises(ValueError):validate_config(bad,LEAD)

    def test_pilot_smoke_rejects_calibration_phase(self):
        from src.structured_pilot import validate_config
        c=cfg_small();c['structured']=dict(phase='calibrate');c['training'].update(fixed_horizon=8,warmup_steps=1)
        with self.assertRaises(ValueError):validate_config(c,LEAD)

    def test_queue_smoke_covers_pilot_evaluation_and_role_metadata(self):
        from scripts.run_queue import run_pending
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            (root/'queue/smoke.yaml').write_text(yaml.safe_dump(dict(task='structured_pilot',config='configs/smoke.yaml',owner=LEAD,purpose='test',expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=cfg_small()):result=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(result,dict(done=1,failed=0))
            path=next((root/'runs').iterdir());m=json.loads((path/'metrics.json').read_text());row=m['phases']['smoke']
            self.assertEqual(m['experiment'],'structured_pilot_v1');self.assertFalse(m['candidate_gate_passed'])
            self.assertEqual(set(m['pools']),{'train','selection'})
            best=min(row['progress'],key=lambda p:p['cross_entropy'])
            self.assertEqual(row['selected_step'],best['step'])
            for role in ('selected','final'):
                self.assertEqual(set(row[role]['selection_views']),{'original','entity_names','edge_order'})
                cp=torch.load(path/f'smoke/checkpoints/multi-{role}.pt',weights_only=True)
                self.assertEqual(cp['config_hash'],row['resolved_config_hash'])
                self.assertEqual(cp['steps'],row[role]['step'])
            counts=row['constant_baseline']['training_counts']
            self.assertEqual(sum(counts),8);self.assertEqual(row['constant_baseline']['selected_class'],counts.index(max(counts)))
            self.assertFalse(any('acceptance' in p.name for p in path.rglob('*')))

    def test_candidate_requires_selected_training_and_all_views(self):
        from src.structured_pilot import candidate_passes
        row=dict(train=dict(both_correct_rate=.9),selection_views={v:dict(both_correct_rate=.9) for v in ('original','entity_names','edge_order')})
        self.assertTrue(candidate_passes(row))
        for part in ('train','original','entity_names','edge_order'):
            bad=copy.deepcopy(row)
            (bad['train'] if part=='train' else bad['selection_views'][part])['both_correct_rate']=.899
            self.assertFalse(candidate_passes(bad))

    def test_calibration_history_and_timing_reject_tampering(self):
        from src.structured_pilot import verify_history
        from src.serialization import file_hash
        rng=torch.Generator().manual_seed(566)
        history=[dict(step=i+1,family_indices=torch.randperm(1200,generator=rng)[:16].tolist(),horizon=8,loss=1.) for i in range(520)]
        row=dict(updates=520,presented_rows=16640,cap=8,measured_steps=500,warmup_steps=20,step_seconds=[.1]*500,seconds_per_step=sum([.1]*500)/500)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'traces').mkdir();hp=path/'traces/multi-history.pt';torch.save(history,hp)
            row.update(history_sha256=file_hash(hp),schedule_hash=digest([{k:h[k] for k in ('step','family_indices','horizon')} for h in history]))
            verify_history(path,row,'calibrate')
            for key,value in (('warmup_steps',19),('step_seconds',[.1]*499),('seconds_per_step',.2)):
                bad=copy.deepcopy(row);bad[key]=value
                with self.assertRaises(ValueError):verify_history(path,bad,'calibrate')
            history[0]['horizon']=7;torch.save(history,hp);row['history_sha256']=file_hash(hp)
            with self.assertRaises(ValueError):verify_history(path,row,'calibrate')

    def test_real_pilot_checks_preparation_before_model_construction(self):
        from src.structured_pilot import run_pilot
        c=load_config(ROOT/'configs/structured_pilot.yaml')
        with tempfile.TemporaryDirectory() as tmp:
            with patch('src.structured_pilot.require_training_machine'),patch('src.structured_pilot.load_inputs',side_effect=ValueError('stale evidence')),patch('src.structured_pilot.run_phase') as build:
                with self.assertRaisesRegex(ValueError,'stale evidence'):
                    with Run(c,'rejected pilot fixture',LEAD,'unittest',root=tmp) as run:run_pilot(c,run,LEAD)
                build.assert_not_called();self.assertEqual(run.record['status'],'failed')
