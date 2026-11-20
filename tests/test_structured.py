import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml
from src.runtime import ROOT, LEAD, Run, load_config, seed_all


def cfg_small():
    c=load_config(ROOT/'configs/smoke.yaml')
    c['data'].update(train_examples=8,validation_examples=4)
    c['training'].update(device='cpu',steps=2,batch_size=4)
    return c


def tokens():
    x=torch.tensor([0,24,1]*32+[30,0,1,31],dtype=torch.long)[None]
    x[0,:12]=torch.tensor([0,24,1,1,25,0,2,26,3,0,27,3])
    return x


class StructuredTests(unittest.TestCase):
    def test_flags_are_visible_and_roles_preserve_incidence(self):
        from src.models.structured import StructuredTransformer
        seed_all(566);model=StructuredTransformer(32,4,128)
        x=tokens();flags=model.endpoint_flags(x)
        self.assertEqual(flags[0,:4].tolist(),[[1,0,0,1],[0,1,1,0],[0,0,0,0],[1,0,0,0]])
        rel=x.clone();rel[:,1:96:3]=29
        self.assertTrue(torch.equal(flags,model.endpoint_flags(rel)))
        renamed=x.clone();perm=torch.arange(24).roll(3)
        mask=renamed<24;renamed[mask]=perm[renamed[mask]]
        self.assertTrue(torch.equal(flags,model.endpoint_flags(renamed)))
        changed=x.clone();changed[0,6]=4
        self.assertTrue(torch.equal(model.endpoint_flags(x),model.endpoint_flags(changed)))
        self.assertFalse(torch.equal(model.encode(x)[:,2],model.encode(changed)[:,2]))
        self.assertEqual(model.encode(x).shape,(1,33,32))
        self.assertFalse(hasattr(model,'position_embedding'));self.assertFalse(hasattr(model,'token_embedding'))

    def test_grammar_rejects_metadata_and_malformed_tokens(self):
        from src.models.structured import StructuredTransformer
        model=StructuredTransformer(32,4,128)
        with self.assertRaises(TypeError):model.encode({'tokens':tokens(),'depth':1})
        for pos,value in ((0,24),(1,23),(2,30),(96,31),(97,24),(98,-1),(99,30)):
            x=tokens();x[0,pos]=value
            with self.assertRaises(ValueError):model.encode(x)
        for x in (tokens().float(),tokens()[:,:99],tokens()[:0]):
            with self.assertRaises(ValueError):model.encode(x)

    def test_global_shared_rollouts_edge_order_and_gradients(self):
        from src.models.structured import StructuredTransformer
        seed_all(566);model=StructuredTransformer(32,4,128).eval();x=tokens()
        swapped=x.clone();swapped[:,:96]=x[:,:96].reshape(1,32,3).flip(1).reshape(1,96)
        with torch.no_grad():
            a,h=model.rollout(x,16);b,j=model.rollout(swapped,16)
        self.assertTrue(torch.allclose(a,b,atol=2e-5,rtol=2e-5))
        self.assertTrue(torch.allclose(h,j,atol=2e-5,rtol=2e-5))
        calls=[];hook=model.block.register_forward_pre_hook(lambda module,args:calls.append(args[0].shape[1]))
        a,h=model.rollout(x,4);hook.remove();self.assertEqual(calls,[33]*4)
        (a.square().mean()+h.square().mean()).backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name);self.assertTrue(bool(torch.isfinite(p.grad).all()),name)
        for p in (model.entity_embedding.weight,model.source_projection.weight,model.target_projection.weight,model.relation_embedding.weight,model.match_projection.weight):
            self.assertGreater(float(p.grad.abs().sum()),0)
        changed=x.clone();changed[:,97:99]=torch.tensor([2,3])
        self.assertFalse(torch.allclose(model.encode(x),model.encode(changed)))

    def test_queue_cpu_smoke_logs_roles_and_raw_traces(self):
        from scripts.run_queue import run_pending
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            (root/'queue/smoke.yaml').write_text(yaml.safe_dump(dict(task='structured',config='configs/smoke.yaml',owner=LEAD,purpose='test',expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=cfg_small()): totals=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(totals,dict(done=1,failed=0))
            path=next((root/'runs').iterdir());m=json.loads((path/'metrics.json').read_text())
            self.assertEqual(m['experiment'],'structured_edges_v1');self.assertEqual(set(m['pools']),{'train','selection'})
            for role in ('selected','final'):
                row=m['phases']['smoke'][role]
                self.assertEqual(set(row['selection_views']),{'original','entity_names','edge_order'})
                trace=torch.load(path/f'smoke/traces/{role}-selection-original.pt',weights_only=True)
                self.assertEqual(trace['logits'].shape,(4,16,6))
                self.assertTrue(bool(torch.isfinite(trace['raw_halt_logits']).all()))
            self.assertFalse(m['candidate_gate_passed'])
            self.assertFalse(any('acceptance' in p.name for p in path.rglob('*')))

    def test_phase_and_hardware_guards(self):
        from src.structured import validate_config
        c=cfg_small();c['structured']=dict(phase='prepare')
        with self.assertRaises(ValueError):validate_config(c,LEAD)
        c=cfg_small();c['structured']=dict(phase='smoke',source_run='real')
        with self.assertRaises(ValueError):validate_config(c,LEAD)
        c=load_config(ROOT/'configs/structured_prepare.yaml')
        with self.assertRaises(PermissionError):validate_config(c,'Tyler Davis')
        c['structured']['phase']='pilot'
        with self.assertRaises(ValueError):validate_config(c,LEAD)

    def test_failed_overfit_blocks_calibration_and_is_logged(self):
        from src.structured import run_structured
        from src.readout import smoke_bank,validate_config
        c=load_config(ROOT/'configs/structured_prepare.yaml');bank=smoke_bank(validate_config(cfg_small(),LEAD));seen=[]
        def failed(model,bank,c,arm,run):
            seen.append(c['multi_query']['phase']);run.metrics['arms']['multi'].update(train_accuracy=.5,distinct_queries=64)
        with tempfile.TemporaryDirectory() as tmp:
            with patch('src.structured.require_training_machine'),patch('src.structured.check_smoke'),patch('src.structured.frozen_inputs',return_value=bank),patch('src.structured.select_device',return_value=torch.device('cpu')),patch('src.structured.fit_arm',side_effect=failed):
                with self.assertRaisesRegex(RuntimeError,'overfit'):
                    with Run(c,'failure fixture',LEAD,'unittest',root=tmp) as run:run_structured(c,run,LEAD)
            self.assertEqual(run.record['status'],'failed')
        self.assertEqual(seen,['overfit'])

    def test_short_calibration_counts_only_measured_steps(self):
        from src.structured import run_structured
        c=cfg_small();c['structured']=dict(phase='calibrate');c['training'].update(fixed_horizon=8,warmup_steps=1)
        with tempfile.TemporaryDirectory() as tmp:
            with Run(c,'timing fixture',LEAD,'unittest',root=tmp) as run:run_structured(c,run,LEAD)
            row=run.metrics['phases']['calibrate'];self.assertEqual(row['updates'],3)
            self.assertEqual(row['warmup_steps'],1);self.assertEqual(row['measured_steps'],2)
            self.assertEqual(row['seconds_per_step'],sum(row['step_seconds'])/2)
            self.assertFalse(list(run.path.rglob('checkpoints/*.pt')))

    def test_preparation_rebuilds_fresh_model_before_calibration(self):
        from src.structured import run_structured
        from src.readout import smoke_bank,validate_config
        c=load_config(ROOT/'configs/structured_prepare.yaml');bank=smoke_bank(validate_config(cfg_small(),LEAD));starts=[]
        def fitted(model,bank,c,arm,run):
            starts.append({k:v.clone() for k,v in model.state_dict().items()})
            with torch.no_grad():next(model.parameters()).add_(1)
            run.metrics['arms']['multi'].update(train_accuracy=1.,distinct_queries=64)
        with tempfile.TemporaryDirectory() as tmp:
            with patch('src.structured.require_training_machine'),patch('src.structured.check_smoke'),patch('src.structured.frozen_inputs',return_value=bank),patch('src.structured.select_device',return_value=torch.device('cpu')),patch('src.structured.fit_arm',side_effect=fitted):
                with Run(c,'reset fixture',LEAD,'unittest',root=tmp) as run:run_structured(c,run,LEAD)
        self.assertEqual(len(starts),2)
        for k in starts[0]:self.assertTrue(torch.equal(starts[0][k],starts[1][k]),k)

    def test_frozen_inputs_reject_corruption_and_missing_source_references(self):
        from src.structured import frozen_inputs,EXPERIMENT
        from src.readout import smoke_bank,validate_config,identity,SOURCE
        from src.serialization import file_hash
        c=validate_config(cfg_small(),LEAD);bank=smoke_bank(c)
        c.pop('readout');c['structured']=dict(phase='preflight',source_run=SOURCE);c['stage']='structured'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for pool,d in bank['pools'].items():
                relative=f'runs/{SOURCE}/traces/multi-selected-{pool}.pt';p=root/relative;p.parent.mkdir(parents=True,exist_ok=True)
                torch.save(d,p);bank['source_inputs'][relative]=file_hash(p)
            with Run(c,'cache fixture',LEAD,'unittest',root=root,run_id='cache') as run:
                torch.save(bank,run.path/'inputs.pt')
                run.metrics.update(experiment=EXPERIMENT,phase='preflight',gate_passed=True,model_executions=0,optimizer_steps=0,inputs_sha256=file_hash(run.path/'inputs.pt'),bank_identity=identity(bank))
            c['structured']['preflight_run']='cache';frozen_inputs(c,root)
            original=(run.path/'inputs.pt').read_bytes();(run.path/'inputs.pt').write_bytes(b'bad')
            with self.assertRaises(ValueError):frozen_inputs(c,root)
            (run.path/'inputs.pt').write_bytes(original)
            bank['source_inputs'].clear();torch.save(bank,run.path/'inputs.pt')
            run.metrics.update(inputs_sha256=file_hash(run.path/'inputs.pt'),bank_identity=identity(bank));run.save()
            with self.assertRaisesRegex(ValueError,'source pools'):frozen_inputs(c,root)

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS unavailable')
    def test_mps_structured_finite_gradients(self):
        from src.models.structured import StructuredTransformer
        model=StructuredTransformer(32,4,128).to('mps');a,h=model.rollout(tokens().to('mps'),4)
        (a.square().mean()+h.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
