"""Verify 038 and analyze its existing training trace; no model construction/forward/optimizer."""
from pathlib import Path
import copy
import hashlib
import json
import math
import sys
import torch
from src.runtime import ROOT, LEAD, Run, digest, load_config
from src.sequence_diagnostic import SOURCES, preparation_inputs, overfit_inputs, manifest
from src.binding_ablation import source_hashes
from src.serialization import file_hash

rid='20261121-195422-885e9313';p=ROOT/'runs'/rid
r=json.loads((p/'run.json').read_text());m=json.loads((p/'metrics.json').read_text());c=load_config(p/'config.yaml')
assert r['status']=='failed' and r['error']=='RuntimeError: parallel sequence overfit failed; all calibration blocked'
assert r['request_path']=='queue/038-sequence-preparation.yaml' and r['device']=='mps' and r['dtype']=='float32'
assert r['seed']==566 and r['config_hash']==digest(c) and r['source_hash']==digest(r['source_files'])
assert all(r['source_files'][k]==v for k,v in source_hashes(SOURCES).items())
assert all(file_hash(p/'source'/name)==value for name,value in r['source_files'].items())
assert (p/'request.yaml').read_bytes()==(ROOT/'queue/failed/038-sequence-preparation.yaml').read_bytes()
assert not list((ROOT/'queue').glob('*.yaml')) and not list((ROOT/'queue/running').glob('*.yaml'))
assert json.loads((ROOT/f'notes/runs/{rid}.md').read_text().split('```json\n')[1].split('\n```')[0])==m
bank=preparation_inputs(c,ROOT)
assert torch.load(p/'bank.pt',map_location='cpu',weights_only=True)==bank
assert file_hash(p/'bank.pt')==m['bank_sha256'] and digest(bank)==m['bank_identity']
assert (p/'manifest.jsonl').read_text()==manifest(bank) and file_hash(p/'manifest.jsonl')==m['manifest_sha256']
assert m['heldout_predictions']==0 and m['preparation_gate_passed'] is False
assert set(m['conditions']['parallel'])=={'overfit'} and m['conditions']['sequential']=={}
assert sorted(x.name for x in (p/'checkpoints').iterdir())==['parallel-overfit.pt']
assert sorted(x.name for x in (p/'traces').iterdir())==['parallel-history.pt','parallel-overfit.pt']
o=m['conditions']['parallel']['overfit'];resolved=load_config(p/'parallel-overfit-config.yaml')
expected=copy.deepcopy(c);expected['training'].update(steps=1500,check_every=50,learning_rate=.003,fixed_horizon=4)
assert resolved==expected and digest(resolved)==o['resolved_config_hash']
assert file_hash(p/'checkpoints/parallel-overfit.pt')==o['checkpoint_id']
cp=torch.load(p/'checkpoints/parallel-overfit.pt',map_location='cpu',weights_only=True)
assert cp['source_hash']==r['source_hash'] and cp['bank_sha256']==m['bank_sha256'] and cp['config_hash']==digest(resolved)
assert cp['condition']=='parallel' and all(torch.isfinite(v).all() for v in cp['model'].values())
assert file_hash(p/'traces/parallel-history.pt')==o['history_sha256']
h=torch.load(p/'traces/parallel-history.pt',map_location='cpu',weights_only=True)
assert h['steps']==o['steps']==1500 and len(h['loss_history'])==1500 and all(math.isfinite(v) for v in h['loss_history'])
assert h['horizon_history']==[4]*1500 and h['checks']==o['progress'] and [v['step'] for v in h['checks']]==list(range(50,1501,50))
g=torch.Generator().manual_seed(566)
for _ in range(1500):torch.randperm(64,generator=g)
assert torch.equal(g.get_state(),h['index_rng_state'])
t=torch.load(p/'traces/parallel-overfit.pt',map_location='cpu',weights_only=True)
assert file_hash(p/'traces/parallel-overfit.pt')==o['measurement']['trace_sha256']
x,y=overfit_inputs(bank,'parallel')
assert torch.equal(t['tokens'],x) and torch.equal(t['targets'],y) and len(torch.unique(x,dim=0))==64
assert t['checkpoint_id']==o['checkpoint_id'] and t['logits'].shape==(64,4,6) and t['raw_halt_logits'].shape==(64,4)
assert all(torch.isfinite(t[k]).all() for k in ('logits','raw_halt_logits'))
correct=(t['logits'].argmax(-1)==y[:,None]).sum(0)
assert correct.tolist()==o['measurement']['correct_by_loop']
assert (correct.double()/64).tolist()==o['measurement']['accuracy_by_loop']
assert float(correct[-1])/64==o['train_accuracy']==h['checks'][-1]['train_accuracy']
ces=[float(torch.nn.functional.cross_entropy(t['logits'][:,i],y)) for i in range(4)]
assert all(abs(a-b)<1e-6 for a,b in zip(ces,o['measurement']['cross_entropy_by_loop']))
pred=t['logits'][:,-1].argmax(-1);lengths=(x==6).nonzero()[:,1];counts=torch.bincount(y,minlength=6)
metrics=dict(source_run=rid,source_status=r['status'],split='training_only',stage='auxiliary_pilot',
    model_executions=0,optimizer_steps=0,new_predictions=0,heldout_predictions=0,
    verified_artifacts=True,source_record_sha256=file_hash(p/'run.json'),source_metrics_sha256=file_hash(p/'metrics.json'),
    source_trace_sha256=o['measurement']['trace_sha256'],source_checkpoint_sha256=o['checkpoint_id'],
    training_examples=64,unique_training_examples=64,source_optimizer_steps=1500,horizon=4,
    correct=int(correct[-1]),accuracy=float(correct[-1])/64,target_counts=counts.tolist(),prediction_counts=torch.bincount(pred,minlength=6).tolist(),
    constant_training_baseline=dict(selection='most frequent label in these64trainingexamples; smallest class on tie',label=int(counts.argmax()),correct=int(counts.max()),accuracy=float(counts.max())/64),
    by_length={str(k):dict(examples=int((lengths==k).sum()),correct=int((pred[lengths==k]==y[lengths==k]).sum())) for k in range(1,5)},
    probability_max_range_across_training_examples=float(t['logits'][:,-1].softmax(-1).amax(0).sub(t['logits'][:,-1].softmax(-1).amin(0)).max()),
    padding_tokens_per_example=dict(minimum=int((x==7).sum(1).min()),maximum=int((x==7).sum(1).max())),
    latin_training_ran=False,calibration_ran=False,pilot_ran=False)
config=copy.deepcopy(c);config['stage']='cached_analysis';config['analysis']=dict(source_run=rid,mode='saved_training_trace_only')
command=f'{sys.executable} -c "exec(open(\'/private/tmp/csci566-verify-sequence-result.py\').read())"'
with Run(config,'Read-only verification and cached training-prediction analysis of failed sequence038',LEAD,command,member=LEAD) as run:
    script=Path('/private/tmp/csci566-verify-sequence-result.py').read_bytes();(run.path/'analysis.py').write_bytes(script)
    run.record.update(device='cpu',dtype='float32',analysis_script_sha256=hashlib.sha256(script).hexdigest(),
        interpretation='Verified training-only failure: two-class prediction concentration, accuracy equals training majority baseline. Cause remains unestablished; no claim about learned composition/generalization.',
        follow_ups='Preserve038failed evidence; do not resume calibration/pilot. Freeze results for clinic; any encoding/optimization experiment requires a new bounded decision.')
    run.metrics.update(metrics)
print('Verified038sources/config/bank/golds/unique inputs/checkpoint/history/raw trace/note copies; zero model executions.')
print('Cached analysis run:',run.run_id)
print(json.dumps(metrics,indent=2))
