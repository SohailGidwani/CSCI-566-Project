import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from src.runtime import ROOT, LEAD, Run, load_config, seed_all


def small_config():
    cfg=load_config(ROOT/'configs/smoke.yaml')
    cfg['data'].update(train_examples=8,validation_examples=4)
    cfg['training'].update(steps=2,batch_size=4,device='cpu')
    return cfg


class QueryReadoutTests(unittest.TestCase):
    def test_identical_parameters_shared_block_and_manual_pooling(self):
        from src.models.query_readout import QueryReadoutTransformer
        models=[]
        for arm in ('constant','query'):
            seed_all(566)
            model=QueryReadoutTransformer(32,4,128,0.,arm)
            models.append(model)
            state=torch.randn(2,100,32);e=torch.randn(2,100,32)
            slots=(96,99) if arm=='constant' else (97,98)
            q=model.selector(torch.cat([e[:,i] for i in slots],-1))
            weights=(state*q[:,None]).sum(-1).div(32**.5).softmax(-1)
            expected=(weights[:,:,None]*state).sum(1)
            self.assertTrue(torch.allclose(model.pool(state,e),expected))
            calls=[]
            hook=model.block.register_forward_hook(lambda *args:calls.append(1))
            answers,raw=model.rollout(torch.zeros(2,100,dtype=torch.long),4)
            hook.remove()
            self.assertEqual(len(calls),4)
            self.assertEqual(answers.shape,(2,4,6));self.assertEqual(raw.shape,(2,4))
            self.assertEqual(sum(p.numel() for p in model.parameters()),22439)
        for a,b in zip(models[0].parameters(),models[1].parameters()): self.assertTrue(torch.equal(a,b))
        with self.assertRaises(ValueError): QueryReadoutTransformer(arm='bad')
        with self.assertRaises(TypeError): models[0].encode({'metadata':'bad'})

    def test_query_selector_has_direct_endpoint_gradient_with_fixed_states(self):
        from src.models.query_readout import QueryReadoutTransformer
        for arm in ('constant','query'):
            seed_all(566)
            model=QueryReadoutTransformer(32,4,128,0.,arm)
            state=torch.randn(2,100,32)
            e=torch.randn(2,100,32,requires_grad=True)
            model.pool(state,e).square().sum().backward()
            gradient=e.grad[:,97:99].abs().sum()
            self.assertTrue(bool(torch.isfinite(e.grad).all()))
            if arm=='query': self.assertGreater(float(gradient),0)
            else: self.assertEqual(float(gradient),0)

    def test_queue_smoke_uses_both_queries_and_never_acceptance(self):
        from scripts.run_queue import run_pending
        cfg=small_config()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            (root/'queue/test.yaml').write_text(yaml.safe_dump(dict(task='readout',config='configs/smoke.yaml',owner=LEAD,purpose='test',expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=cfg): result=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(result,dict(done=1,failed=0))
            folder=next((root/'runs').iterdir());m=json.loads((folder/'metrics.json').read_text())
            a,b=[m['phases']['smoke'][arm] for arm in ('constant','query')]
            for key in ('initial_parameter_hash','schedule_hash','updates','presented_rows'): self.assertEqual(a[key],b[key])
            self.assertEqual(a['presented_rows'],8)
            for arm in ('constant','query'):
                for role in ('selected','final'):
                    row=m['phases']['smoke'][arm][role]
                    self.assertEqual(set(row['selection_views']),{'original','entity_names','edge_order'})
                    path=folder/f'smoke/{arm}/checkpoints/multi-{role}.pt'
                    cp=torch.load(path,weights_only=True)
                    self.assertEqual(cp['arm'],'multi')
                    self.assertEqual(cp['config_hash'],m['phases']['smoke'][arm]['resolved_config_hash'])
                    self.assertEqual(row['step'],cp['steps'])
            self.assertFalse(m['candidate_gate_passed'])
            self.assertFalse(any('acceptance' in p.name for p in folder.rglob('*')))

    def test_smoke_bounds_and_real_hardware_cannot_be_bypassed(self):
        from src.readout import validate_config
        cfg=small_config();cfg['readout']=dict(phase='prepare')
        with self.assertRaises(ValueError): validate_config(cfg,LEAD)
        cfg=small_config();cfg['readout']=dict(phase='smoke',source_run='real')
        with self.assertRaises(ValueError): validate_config(cfg,LEAD)
        cfg=load_config(ROOT/'configs/readout_prepare.yaml')
        with self.assertRaises(PermissionError): validate_config(cfg,'Tyler Davis')
        cfg=load_config(ROOT/'configs/readout_pilot.yaml')
        cfg['readout']['budget_frozen']=False
        with self.assertRaises(ValueError): validate_config(cfg,LEAD)

    def test_prepare_stops_before_calibration_when_overfit_fails(self):
        from src.readout import run_readout, smoke_bank, validate_config
        cfg=load_config(ROOT/'configs/readout_prepare.yaml')
        bank=smoke_bank(validate_config(small_config(),LEAD))
        seen=[]
        def fail(model,bank_arg,config,arm,run):
            seen.append(config['multi_query']['phase'])
            raise RuntimeError('deliberate overfit failure')
        with tempfile.TemporaryDirectory() as tmp:
            with patch('src.readout.require_training_machine'),patch('src.readout.frozen_inputs',return_value=bank),patch('src.readout.check_smoke'),patch('src.readout.select_device',return_value=torch.device('cpu')),patch('src.readout.fit_arm',side_effect=fail):
                with self.assertRaisesRegex(RuntimeError,'deliberate'):
                    with Run(cfg,'failure fixture',LEAD,'unittest',root=tmp) as run: run_readout(cfg,run,LEAD)
                self.assertEqual(run.record['status'],'failed')
        self.assertEqual(seen,['overfit'])

    def test_calibration_reinitializes_and_uses_cap8(self):
        from src.readout import run_readout
        cfg=small_config();cfg['readout']=dict(phase='calibrate')
        cfg['training'].update(fixed_horizon=8,warmup_steps=1)
        with tempfile.TemporaryDirectory() as tmp:
            with Run(cfg,'short calibration',LEAD,'unittest',root=tmp) as run: run_readout(cfg,run,LEAD)
            a,b=[run.metrics['phases']['calibrate'][arm] for arm in ('constant','query')]
            self.assertEqual(a['initial_parameter_hash'],b['initial_parameter_hash'])
            self.assertEqual(a['schedule_hash'],b['schedule_hash'])
            for arm,row in run.metrics['phases']['calibrate'].items():
                self.assertEqual(row['measured_steps'],2);self.assertEqual(row['warmup_steps'],1)
                self.assertEqual(len(row['step_seconds']),2)
                history=torch.load(run.path/f'calibrate/{arm}/traces/multi-history.pt',weights_only=True)
                self.assertEqual([h['horizon'] for h in history],[8,8,8])
            self.assertFalse(list(run.path.rglob('checkpoints/*.pt')))

    def test_source_reader_never_opens_acceptance_and_rejects_tampering(self):
        from src.readout import smoke_bank,validate_config,source_bank,SOURCE
        from src.serialization import file_hash
        cfg=validate_config(small_config(),LEAD);bank=smoke_bank(cfg)
        cfg['readout']['source_run']=SOURCE
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with Run(cfg,'source input fixture',LEAD,'unittest',root=root,run_id=SOURCE) as run:
                (run.path/'traces').mkdir()
                selected=dict(checkpoint_id='fixture')
                for pool,d in bank['pools'].items():
                    path=run.path/f'traces/multi-selected-{pool}.pt'
                    torch.save(dict(tokens=d['tokens'].reshape(-1,100),targets=d['targets'].flatten(),checkpoint_id='fixture'),path)
                    selected[pool]=dict(trace_sha256=file_hash(path))
                run.metrics.update(experiment='multi_query_v1',phase='pilot',arms=dict(multi=dict(selected=selected)))
            original=torch.load;opened=[]
            def tracked(path,*args,**kwargs):
                opened.append(Path(path).name)
                return original(path,*args,**kwargs)
            with patch('src.readout.torch.load',side_effect=tracked): loaded=source_bank(cfg,root)
            self.assertEqual(set(opened),{'multi-selected-train.pt','multi-selected-selection.pt'})
            self.assertEqual(set(loaded['pools']),{'train','selection'})
            (run.path/'traces/multi-selected-train.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'input trace'): source_bank(cfg,root)

    def test_frozen_inputs_validate_gold_groups_and_hash(self):
        from src.readout import smoke_bank,validate_config,validate_inputs,identity,frozen_inputs,EXPERIMENT,SOURCE
        from src.serialization import file_hash
        cfg=validate_config(small_config(),LEAD);bank=smoke_bank(cfg)
        broken=copy.deepcopy(bank);broken['pools']['train']['targets'][0,0]=99
        with self.assertRaises(ValueError): validate_inputs(broken,cfg)
        broken=copy.deepcopy(bank);broken['pools']['train']['tokens'][1]=broken['pools']['train']['tokens'][0];broken['pools']['train']['targets'][1]=broken['pools']['train']['targets'][0]
        with self.assertRaisesRegex(ValueError,'Repeated group'): validate_inputs(broken,cfg)
        cfg['stage']='readout';cfg['readout'].update(phase='preflight',source_run=SOURCE)
        with tempfile.TemporaryDirectory() as tmp:
            for pool,d in bank['pools'].items():
                relative=f'runs/{SOURCE}/traces/multi-selected-{pool}.pt'
                path=Path(tmp)/relative;path.parent.mkdir(parents=True,exist_ok=True)
                torch.save(d,path);bank['source_inputs'][relative]=file_hash(path)
            with Run(cfg,'cached inputs fixture',LEAD,'unittest',root=tmp,run_id='cache') as run:
                torch.save(bank,run.path/'inputs.pt')
                run.metrics.update(experiment=EXPERIMENT,phase='preflight',gate_passed=True,model_executions=0,
                                   inputs_sha256=file_hash(run.path/'inputs.pt'),bank_identity=identity(bank))
            cfg['readout']['preflight_run']='cache'
            frozen_inputs(cfg,Path(tmp))
            original=(run.path/'inputs.pt').read_bytes()
            (run.path/'inputs.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'preflight mismatch'): frozen_inputs(cfg,Path(tmp))
            (run.path/'inputs.pt').write_bytes(original)
            bank['source_inputs'].clear()
            torch.save(bank,run.path/'inputs.pt')
            run.metrics.update(inputs_sha256=file_hash(run.path/'inputs.pt'),bank_identity=identity(bank));run.save()
            with self.assertRaisesRegex(ValueError,'exact train/selection'): frozen_inputs(cfg,Path(tmp))

    def test_candidate_decision_retains_constant_success_and_stops_both_failure(self):
        from src.readout import choose_candidate
        def row(score,ce):
            return dict(selected_ce=ce,selected=dict(train=dict(both_correct_rate=score),selection_views={v:dict(both_correct_rate=score) for v in ('original','entity_names','edge_order')}))
        results=dict(constant=row(.95,1.),query=row(.1,2.))
        self.assertEqual(choose_candidate(results,False),'constant')
        self.assertIsNone(choose_candidate(results,True))
        results['query']=row(.96,.8)
        self.assertEqual(choose_candidate(results,False),'query')
        results=dict(constant=row(.1,1.),query=row(.1,1.))
        self.assertIsNone(choose_candidate(results,False))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS unavailable')
    def test_mps_readout_training_has_finite_gradients(self):
        from src.models.query_readout import QueryReadoutTransformer
        from src.readout import smoke_bank,validate_config
        from src.multi_query import paired_batch
        bank=smoke_bank(validate_config(small_config(),LEAD))
        for arm in ('constant','query'):
            model=QueryReadoutTransformer(32,4,128,0.,arm).to('mps')
            x,y=paired_batch(bank['pools']['train'],torch.tensor([0,1]),'multi',566,1,True)
            logits,_=model.rollout(x.to('mps'),4)
            torch.nn.functional.cross_entropy(logits[:,-1],y.to('mps')).backward()
            self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None))
            self.assertGreater(float(model.selector.weight.grad.abs().sum()),0)
