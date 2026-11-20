"""One calibrated structured-edge pilot; prior preparation records stay immutable."""
import copy
import json
import math

import torch
import yaml
from src.binding_ablation import _folder, source_hashes
from src.multi_query import paired_batch, measure_pairs
from src.readout import SOURCE, smoke_bank, identity, validate_inputs
from src.structured import SOURCES as PREPARATION_SOURCES, resolved_config, run_phase, model_for, validate_config as validate_preparation
from src.serialization import file_hash, serialize_tokens
from src.data.generator import namespace_seed
from src.runtime import digest, load_config, require_training_machine, select_device

EXPERIMENT='structured_pilot_v1'
LEGACY_DISPATCH='55b5d49d4ae664950fbc00d8f5309dda2cf81bc50f18406785a5c398d6149659'
NUMERICAL=tuple(p for p in PREPARATION_SOURCES if p!='scripts/run_queue.py')
SOURCES=PREPARATION_SOURCES+('src/structured_pilot.py','scripts/structured_pilot.py')


def validate_config(config,member):
    if config['stage']=='smoke':
        c=validate_preparation(config,member)
        if c['structured']['phase']!='smoke':raise ValueError('Pilot smoke must exercise sampled training and evaluation')
        return c
    c=copy.deepcopy(config);q=c['structured'];t=c['training']
    if (q['phase']!='pilot' or q.get('budget_frozen') is not True or t['steps']!=2000 or t['check_every']!=250
            or q.get('prepare_run')!='20261118-193548-0452b5ec'
            or q.get('budget')!=dict(steps=2000,check_every=250,prepare_run=q['prepare_run'])):
        raise ValueError('Frozen2000-update budget requires verified032preparation')
    adapter=copy.deepcopy(c);adapter['structured']['phase']='preflight';adapter['training']['steps']=0
    validate_preparation(adapter,member)
    require_training_machine(member)
    return c


def evidence(config,root,run_id,phase,legacy):
    folder=_folder(root,run_id,phase)
    r=json.loads((folder/'run.json').read_text());m=json.loads((folder/'metrics.json').read_text());prior=load_config(folder/'config.yaml')
    expected='structured_edges_v1' if legacy else EXPERIMENT
    if (r['status']!='ok' or m.get('experiment')!=expected or m.get('phase')!=phase or m.get('gate_passed') is not True
            or r['config_hash']!=digest(prior) or r['source_hash']!=digest(r['source_files'])
            or any(r['source_files'].get(k)!=v for k,v in source_hashes(NUMERICAL if legacy else SOURCES).items())):
        raise ValueError('Failed or stale structured pilot prerequisite')
    # Only queue routing changed since032; all numerical code and archived bytes must still match.
    if legacy and r['source_files'].get('scripts/run_queue.py')!=LEGACY_DISPATCH:
        raise ValueError('Unreviewed historical dispatcher')
    for name,value in r['source_files'].items():
        if file_hash(folder/'source'/name)!=value:raise ValueError('Prerequisite source snapshot mismatch')
    if phase=='smoke':
        if prior['stage']!='smoke':raise ValueError('Bounded pilot smoke required')
    elif (prior['stage']!='structured' or any(prior[k]!=config[k] for k in ('seed','data','model','conditions'))
          or prior['structured']['source_run']!=config['structured']['source_run']):
        raise ValueError('Prerequisite data/model mismatch')
    return folder,r,m,prior


def load_inputs(config,root):
    folder,_,m,_=evidence(config,root,config['structured']['preflight_run'],'preflight',True)
    if m.get('model_executions')!=0 or m.get('optimizer_steps')!=0 or file_hash(folder/'inputs.pt')!=m['inputs_sha256']:
        raise ValueError('Input preflight mismatch')
    bank=torch.load(folder/'inputs.pt',map_location='cpu',weights_only=True)
    required={f'runs/{SOURCE}/traces/multi-selected-{p}.pt' for p in ('train','selection')}
    if identity(bank)!=m['bank_identity'] or set(bank['source_inputs'])!=required:raise ValueError('Frozen input identity mismatch')
    for name,value in bank['source_inputs'].items():
        if file_hash(root/name)!=value:raise ValueError('Frozen source input changed')
    validate_inputs(bank,config)
    return bank


def verify_history(path,row,phase):
    hp=path/'traces/multi-history.pt'
    if file_hash(hp)!=row['history_sha256']:raise ValueError('Preparation history changed')
    history=torch.load(hp,map_location='cpu',weights_only=True);rng=torch.Generator().manual_seed(566)
    count=32 if phase=='overfit' else 1200;cap=4 if phase=='overfit' else 8
    if len(history)!=row['updates'] or row['presented_rows']!=32*len(history):raise ValueError('Preparation update count mismatch')
    for step,h in enumerate(history,1):
        if h['step']!=step or h['horizon']!=cap or h['family_indices']!=torch.randperm(count,generator=rng)[:16].tolist() or not math.isfinite(h['loss']):
            raise ValueError('Preparation sampling/cap/loss mismatch')
    if digest([{k:h[k] for k in ('step','family_indices','horizon')} for h in history])!=row['schedule_hash']:
        raise ValueError('Preparation schedule hash mismatch')
    if phase=='calibrate':
        times=row['step_seconds']
        if (row['cap']!=8 or row['warmup_steps']!=20 or row['measured_steps']!=500 or len(history)!=520 or len(times)!=500
                or any(not math.isfinite(v) or v<=0 for v in times)
                or not math.isclose(row['seconds_per_step'],sum(times)/500,rel_tol=1e-12)
                or list((path/'checkpoints').glob('*.pt'))):raise ValueError('Fresh500-step calibration required')


def check_prepare(config,root,bank):
    folder,r,m,prior=evidence(config,root,config['structured']['prepare_run'],'prepare',True)
    if (r['device']!='mps' or r['dtype']!='float32' or r['seed']!=566 or m['bank_identity']!=identity(bank)
            or prior['structured']['preflight_run']!=config['structured']['preflight_run'] or set(m['phases'])!={'overfit','calibrate'}):
        raise ValueError('Preparation device/input/phase mismatch')
    for phase,row in m['phases'].items():
        path=folder/phase;c=load_config(path/'config.yaml')
        if c!=resolved_config(prior,phase) or digest(c)!=row['resolved_config_hash'] or row['unique_parameters']!=286215:
            raise ValueError('Preparation resolved configuration mismatch')
        verify_history(path,row,phase)
        if phase=='overfit':
            if (row['train_accuracy']!=1. or row['families']!=32 or row['distinct_queries']!=64
                    or row['presented_examples']!=64 or row['horizon']!=4 or not 50<=row['updates']<=1500):
                raise ValueError('64-question overfit required')
            cp_path=path/'checkpoints/multi-final.pt';tp=path/'traces/multi-overfit.pt'
            if file_hash(cp_path)!=row['checkpoint_id'] or file_hash(tp)!=row['trace_sha256']:raise ValueError('Overfit artifacts changed')
            cp=torch.load(cp_path,map_location='cpu',weights_only=True);tr=torch.load(tp,map_location='cpu',weights_only=True)
            data={k:v[:32] for k,v in bank['pools']['train'].items()};x,y=paired_batch(data,torch.arange(32),'multi',566,0,False)
            if (cp['config_hash']!=digest(c) or cp['source_hash']!=r['source_hash'] or cp['bank_identity']!=m['bank_identity']
                    or cp['steps']!=row['updates'] or tr['checkpoint_id']!=row['checkpoint_id']
                    or not torch.equal(x,tr['tokens']) or not torch.equal(y,tr['targets'])
                    or not bool(torch.isfinite(tr['logits']).all()) or not bool(torch.isfinite(tr['raw_halt_logits']).all())
                    or not all(bool(torch.isfinite(v).all()) for v in cp['model'].values())
                    or int((tr['logits'][:,3].argmax(-1)==y).sum())!=64):raise ValueError('Overfit identities/answers mismatch')
    if m['phases']['overfit']['initial_parameter_hash']!=m['phases']['calibrate']['initial_parameter_hash']:
        raise ValueError('Calibration must restart from fresh weights')
    return m


def candidate_passes(selected):
    return selected['train']['both_correct_rate']>=.9 and all(selected['selection_views'][v]['both_correct_rate']>=.9 for v in ('original','entity_names','edge_order'))


def evaluate(config,bank,run,device,phase):
    c=resolved_config(config,phase);path=run.path/phase;result=run.metrics['phases'][phase]
    for role in ('selected','final'):
        cp_path=path/f'checkpoints/multi-{role}.pt';cp=torch.load(cp_path,map_location='cpu',weights_only=True)
        if cp['config_hash']!=digest(c) or cp['source_hash']!=run.record['source_hash'] or cp['bank_identity']!=run.metrics['bank_identity']:
            raise ValueError('Pilot checkpoint provenance mismatch')
        model=model_for(c,device);model.load_state_dict(cp['model']);model.eval();cp_id=file_hash(cp_path)
        row=result[role]=dict(step=cp['steps'],checkpoint_id=cp_id,selection_views={})
        row['train']=measure_pairs(model,bank['pools']['train'],8,c['training']['batch_size'],path/f'traces/{role}-train.pt',cp_id)
        original=bank['pools']['selection']
        for view in ('original','entity_names','edge_order'):
            data=dict(original)
            if view!='original':
                seed=namespace_seed(c['seed'],f'structured-selection:{view}')
                data['tokens']=torch.stack([serialize_tokens(original['tokens'][:,j],seed,rename=view=='entity_names',reorder=view=='edge_order') for j in (0,1)],1)
            row['selection_views'][view]=measure_pairs(model,data,16 if view=='original' else 8,c['training']['batch_size'],path/f'traces/{role}-selection-{view}.pt',cp_id)
        run.save()
    counts=torch.bincount(bank['pools']['train']['targets'].flatten(),minlength=6);label=int(counts.argmax())
    result['constant_baseline']=dict(training_counts=counts.tolist(),selected_class=label,selection_accuracy=float((bank['pools']['selection']['targets']==label).double().mean()))
    run.metrics.update(candidate_gate_passed=config['stage']!='smoke' and candidate_passes(result['selected']),confirmation_required=True)


def run_pilot(config,run,member):
    c=validate_config(config,member);run.config=c;run.record.update(config_hash=digest(c),stage=c['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    phase='smoke' if c['stage']=='smoke' else 'pilot';run.metrics.update(experiment=EXPERIMENT,phase=phase,stage='pilot',split='ID')
    if phase=='smoke':bank=smoke_bank(c)
    else:
        bank=load_inputs(c,run.root);check_prepare(c,run.root,bank)
        _,_,sm,_=evidence(c,run.root,c['structured']['smoke_run'],'smoke',False)
        if sm.get('candidate_gate_passed') is not False or 'selected' not in sm.get('phases',{}).get('smoke',{}):raise ValueError('Full pilot CPU smoke required')
    run.metrics.update(bank_identity=identity(bank),source_inputs=bank['source_inputs'],pools={p:dict(families=len(d['tokens']),query_rows=d['targets'].numel()) for p,d in bank['pools'].items()})
    device=select_device(c['training']['device']);run.record.update(device=str(device),dtype='float32',model_class='StructuredTransformer')
    run_phase(c,bank,phase,run,device);evaluate(c,bank,run,device,phase)
    run.metrics['gate_passed']=True
    run.record['interpretation']='Selection-only structured retrieval screen with engineered matching; not learned binding, fresh confirmation or composition evidence.'
    run.record['follow_ups']='Stop. Passing selected gate requires separately frozen fresh confirmation; otherwise end recovery. No continuation, halting or OOD.'
    return run.metrics
