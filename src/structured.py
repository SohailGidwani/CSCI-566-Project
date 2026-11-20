"""Bounded structured-edge recovery; immutable historical records, no acceptance inputs."""
import copy
import json
from types import SimpleNamespace

import torch
import yaml
from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.models.structured import StructuredTransformer
from src.multi_query import fit_arm, measure_pairs
from src.readout import PROTECTED, SOURCE, source_bank, smoke_bank, identity, validate_inputs
from src.serialization import file_hash, serialize_tokens
from src.data.generator import namespace_seed
from src.runtime import digest, load_config, require_smoke_limits, require_training_machine, seed_all, select_device

EXPERIMENT='structured_edges_v1'
SOURCES=PROTECTED+('src/readout.py','src/models/structured.py','src/structured.py','scripts/structured.py','scripts/run_queue.py')


def validate_config(config,member):
    c=copy.deepcopy(config)
    if c['stage']=='smoke':
        require_smoke_limits(c)
        c['conditions']=['parallel'];c['data'].update(train_depths=[1],validation_depths=[1])
        c.setdefault('structured',dict(phase='smoke'))
        c['training'].setdefault('check_every',min(8,c['training']['steps']))
        if set(c['structured'])!={'phase'} or c['structured']['phase'] not in ('smoke','calibrate'):
            raise ValueError('Smoke cannot access real phases or evidence')
    q,d,t=c['structured'],c['data'],c['training']
    if (c['conditions']!=['parallel'] or d['train_depths']!=[1] or d['validation_depths']!=[1]
            or any(type(n) is not int or n<2 or n%2 for n in (d['train_examples'],d['validation_examples'],t['batch_size']))
            or t['batch_size']>d['train_examples'] or t['max_steps']!=8 or t['dtype']!='float32'):
        raise ValueError('Depth-one paired rows, FP32 and cap8 required')
    if c['stage']!='smoke':
        if (c['stage']!='structured' or q['phase'] not in ('preflight','prepare') or q.get('source_run')!=SOURCE
                or c['seed']!=566 or d['train_examples']!=2400 or d['validation_examples']!=800
                or c['model']!=dict(width=128,attention_heads=4,ffn_width=512,shared_layers_per_loop=1,input_injection=True,recurrence_index_embedding=False,dropout=0.)):
            raise ValueError('Frozen recovery settings; pilot is not activated')
        expected=dict(device='mps',dtype='float32',batch_size=32,optimizer='adamw',learning_rate=.0003,
                      weight_decay=.01,gradient_clip_norm=1.,max_steps=8,steps=0,cpu_threads=1)
        if any(t.get(k)!=v for k,v in expected.items()) or t.get('fixed_horizon') is not None:
            raise ValueError('Frozen recovery optimization mismatch')
        if q['phase']!='preflight':require_training_machine(member)
    elif q['phase']=='calibrate':
        if t.get('fixed_horizon')!=8:raise ValueError('Calibration requires fixed cap8')
    elif t.get('fixed_horizon') is not None or not 1<=t['check_every']<=t['steps']:
        raise ValueError('Sampled smoke horizons and bounded validation required')
    return c


def evidence(config,root,run_id,phase):
    folder=_folder(root,run_id,phase)
    r=json.loads((folder/'run.json').read_text());m=json.loads((folder/'metrics.json').read_text());prior=load_config(folder/'config.yaml')
    if (r['status']!='ok' or m.get('experiment')!=EXPERIMENT or m.get('phase')!=phase or m.get('gate_passed') is not True
            or r['config_hash']!=digest(prior) or r['source_hash']!=digest(r['source_files'])
            or any(r['source_files'].get(k)!=v for k,v in source_hashes(SOURCES).items())):
        raise ValueError('Missing, failed or stale structured evidence')
    for name,value in r['source_files'].items():
        if file_hash(folder/'source'/name)!=value:raise ValueError('Structured source snapshot mismatch')
    if phase=='smoke':
        if prior['stage']!='smoke':raise ValueError('Bounded smoke required')
    elif (prior['stage']!='structured' or any(prior[k]!=config[k] for k in ('seed','data','model','conditions'))
          or prior['structured']['source_run']!=config['structured']['source_run']):
        raise ValueError('Structured prerequisite config mismatch')
    return folder,r,m,prior


def check_smoke(config,root):
    _,_,m,_=evidence(config,root,config['structured'].get('smoke_run'),'smoke')
    if m.get('candidate_gate_passed') is not False or 'selected' not in m.get('phases',{}).get('smoke',{}):
        raise ValueError('Full structured CPU smoke required')


def frozen_inputs(config,root):
    folder,_,m,_=evidence(config,root,config['structured'].get('preflight_run'),'preflight')
    if m.get('model_executions')!=0 or m.get('optimizer_steps')!=0 or file_hash(folder/'inputs.pt')!=m['inputs_sha256']:
        raise ValueError('Structured input preflight mismatch')
    bank=torch.load(folder/'inputs.pt',map_location='cpu',weights_only=True)
    required={f'runs/{SOURCE}/traces/multi-selected-{p}.pt' for p in ('train','selection')}
    if identity(bank)!=m['bank_identity'] or set(bank['source_inputs'])!=required:raise ValueError('Frozen source pools mismatch')
    for name,value in bank['source_inputs'].items():
        if file_hash(root/name)!=value:raise ValueError('Frozen source input changed')
    validate_inputs(bank,config)
    return bank


def resolved_config(config,phase):
    c=copy.deepcopy(config);c['multi_query']=dict(phase=phase)
    if config['stage']!='smoke':
        if phase=='overfit':c['training'].update(steps=1500,check_every=50,fixed_horizon=4,learning_rate=.003)
        elif phase=='calibrate':c['training'].update(steps=500,warmup_steps=20,fixed_horizon=8,learning_rate=.0003)
    return c


def model_for(config,device):
    seed_all(config['seed'],config['training']['cpu_threads']);m=config['model']
    return StructuredTransformer(m['width'],m['attention_heads'],m['ffn_width'],m['dropout']).to(device)


def run_phase(config,bank,phase,run,device):
    c=resolved_config(config,phase);model=model_for(c,device);path=run.path/phase
    for name in ('checkpoints','traces'):(path/name).mkdir(parents=True,exist_ok=True)
    (path/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    row=dict(initial_parameter_hash=_parameter_hash(model),unique_parameters=sum(p.numel() for p in model.parameters()),resolved_config_hash=digest(c))
    run.metrics.setdefault('phases',{})[phase]=row
    child=SimpleNamespace(path=path,record=run.record,metrics=dict(arms={'multi':row},bank_identity=run.metrics['bank_identity']),save=run.save)
    print(f'structured {phase}',flush=True)
    fit_arm(model,bank,c,'multi',child);run.save()
    if phase=='overfit' and (row.get('train_accuracy')!=1. or row.get('distinct_queries')!=64):
        raise RuntimeError('Structured overfit failed; stop before calibration')


def evaluate_smoke(config,bank,run,device):
    c=resolved_config(config,'smoke');path=run.path/'smoke';result=run.metrics['phases']['smoke']
    for role in ('selected','final'):
        cp_path=path/f'checkpoints/multi-{role}.pt';cp=torch.load(cp_path,map_location='cpu',weights_only=True)
        if cp['config_hash']!=digest(c) or cp['source_hash']!=run.record['source_hash'] or cp['bank_identity']!=run.metrics['bank_identity']:
            raise ValueError('Structured checkpoint provenance mismatch')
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
    run.metrics.update(candidate_gate_passed=False,confirmation_required=True)


def run_structured(config,run,member):
    config=validate_config(config,member);run.config=config;run.record.update(config_hash=digest(config),stage=config['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    phase=config['structured']['phase'];run.metrics.update(experiment=EXPERIMENT,phase=phase,stage='pilot',split='ID')
    if config['stage']=='smoke':bank=smoke_bank(config)
    elif phase=='preflight':
        adapter=copy.deepcopy(config);adapter['readout']=dict(source_run=config['structured']['source_run'])
        bank=source_bank(adapter,run.root)
    else:
        check_smoke(config,run.root);bank=frozen_inputs(config,run.root)
    run.metrics.update(bank_identity=identity(bank),source_inputs=bank['source_inputs'],pools={p:dict(families=len(d['tokens']),query_rows=d['targets'].numel()) for p,d in bank['pools'].items()})
    if phase=='preflight':
        torch.save(bank,run.path/'inputs.pt');run.metrics.update(inputs_sha256=file_hash(run.path/'inputs.pt'),model_executions=0,optimizer_steps=0,gate_passed=True)
        run.record.update(device='cpu',dtype='float32',interpretation='Input integrity only; train/selection, no acceptance or model execution.')
        return run.metrics
    device=select_device(config['training']['device']);run.record.update(device=str(device),dtype='float32',model_class='StructuredTransformer')
    for current in (('overfit','calibrate') if phase=='prepare' else (phase,)):
        run_phase(config,bank,current,run,device)
    if phase=='prepare' and run.metrics['phases']['overfit']['initial_parameter_hash']!=run.metrics['phases']['calibrate']['initial_parameter_hash']:
        raise ValueError('Calibration must use fresh initialization')
    if phase=='smoke':evaluate_smoke(config,bank,run,device)
    run.metrics['gate_passed']=True
    run.record['interpretation']='Engineered visible query binding; preparation/smoke only, not learned matching or composition evidence.'
    run.record['follow_ups']='Review preparation timings before one pilot budget. No acceptance/OOD. Recovery cutoff November21evening.'
    return run.metrics
