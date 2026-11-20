"""One matched composition pilot, selected only on ID1–4; OOD7–12 remains sealed."""
import copy
import hashlib
import json
import math

import torch
import yaml
from torch.nn import functional as F
from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.data.generator import namespace_seed
from src.runtime import digest, load_config, require_training_machine, select_device
from src.serialization import file_hash, measure
from src.structured import model_for
from src.structured_composition import (CONDITIONS, SOURCES as PREP_SOURCES, POLICY, build_bank,
    validate_bank, overfit_indices, prerequisites, validate_config as validate_preparation)
from src.train import train_steps

EXPERIMENT='structured_composition_pilot_v1'
PREPARE='20261120-114700-e2eb96c5'
RECORD_HASH='7713961f1f582995bbd808feabacc755f0b05df92975354857cee9a7d00ec335'
METRICS_HASH='57b74e952c9e9e90e80e5007b5d6c416cacf5b151a412e1e79b32098a729a0ec'
LEGACY_DISPATCH='81647f97182dff1f3832006bb2d83f802b5979fa1ed215c40d8a723cb9d10be1'
NUMERICAL=tuple(p for p in PREP_SOURCES if p!='scripts/run_queue.py')
SOURCES=PREP_SOURCES+('src/composition_pilot.py','scripts/composition_pilot.py')
LOOPS=(1,2,4,6,8,12,16)
SMOKE_NAMESPACE='composition-pilot-smoke-v1'


def validate_config(config,member):
    if config['stage']=='smoke':
        c=validate_preparation(config,member)
        if c['composition']['phase']!='smoke' or c['training'].get('fixed_horizon') is not None:
            raise ValueError('Pilot smoke must exercise sampled horizons')
        c['training']['check_every']=min(8,c['training']['steps'])
    else:
        c=copy.deepcopy(config);q=c['composition'];t=c['training']
        if (q['phase']!='pilot' or q.get('prepare_run')!=PREPARE or q.get('budget_frozen') is not True
                or t['steps']!=2000 or t['check_every']!=250 or t.get('fixed_horizon') is not None
                or q.get('budget')!=dict(steps=2000,check_every=250,prepare_run=PREPARE)):
            raise ValueError('Frozen2000-update paired budget requires036')
        adapter=copy.deepcopy(c);adapter['composition']['phase']='preflight';adapter['training']['steps']=0
        validate_preparation(adapter,member);require_training_machine(member)
    if c['evaluation'].get('select_on')!='id_validation_only' or c['evaluation']['caps']!=[8,16]:
        raise ValueError('Selection only IDcap8, with cap16 diagnostic')
    return c


def preparation(config,root):
    folder=_folder(root,PREPARE,'preparation')
    if file_hash(folder/'run.json')!=RECORD_HASH or file_hash(folder/'metrics.json')!=METRICS_HASH:
        raise ValueError('036 preparation record changed')
    r=json.loads((folder/'run.json').read_text());m=json.loads((folder/'metrics.json').read_text());prior=load_config(folder/'config.yaml')
    if (r['status']!='ok' or r['device']!='mps' or r['dtype']!='float32' or m['phase']!='prepare'
            or m.get('preparation_gate_passed') is not True or m['heldout_predictions']!=0
            or r['config_hash']!=digest(prior) or r['source_hash']!=digest(r['source_files'])
            or any(prior[k]!=config[k] for k in ('seed','model','data','conditions'))
            or any(r['source_files'].get(k)!=v for k,v in source_hashes(NUMERICAL).items())
            or r['source_files'].get('scripts/run_queue.py')!=LEGACY_DISPATCH):
        raise ValueError('Failed/stale or mismatched036 prerequisite')
    for name,value in r['source_files'].items():
        if file_hash(folder/'source'/name)!=value:raise ValueError('036 archived source changed')
    prerequisites(root)
    if file_hash(folder/'bank.pt')!=m['bank_sha256'] or file_hash(folder/'manifest.jsonl')!=m['manifest_sha256']:
        raise ValueError('036 frozen bank changed')
    bank=torch.load(folder/'bank.pt',map_location='cpu',weights_only=True);validate_bank(bank,config)
    if bank['manifest']!=[json.loads(line) for line in (folder/'manifest.jsonl').read_text().splitlines()]:raise ValueError('036 manifest mismatch')
    preflight=_folder(root,prior['composition']['preflight_run'],'inputs')
    pm=json.loads((preflight/'metrics.json').read_text())
    if file_hash(preflight/'bank.pt')!=pm['bank_sha256'] or pm['manifest_sha256']!=m['manifest_sha256']:
        raise ValueError('Original input preflight changed')
    frozen=torch.load(preflight/'bank.pt',map_location='cpu',weights_only=True)
    for pool in ('train','validation'):
        if not torch.equal(frozen[pool]['tokens'],bank[pool]['tokens']):raise ValueError('036 input bytes changed')
        for condition in CONDITIONS:
            if not torch.equal(frozen[pool]['targets'][condition],bank[pool]['targets'][condition]):raise ValueError('036 labels changed')
    initial=[];indices=overfit_indices(bank)
    for condition in CONDITIONS:
        phases=m['conditions'][condition]
        for phase,suffix in (('overfit','overfit'),('calibrate','calibration')):
            row=phases[phase];initial.append(row['initial_parameter_hash']);c=load_config(folder/f'{condition}-{phase}-config.yaml')
            expected=copy.deepcopy(prior);expected['training'].update(steps=1500 if phase=='overfit' else 500,check_every=50,
                learning_rate=.003 if phase=='overfit' else .0003,fixed_horizon=4 if phase=='overfit' else 8)
            if phase=='calibrate':expected['training']['warmup_steps']=20
            if c!=expected or digest(c)!=row['resolved_config_hash'] or row['unique_parameters']!=286215:
                raise ValueError('036 resolved phase mismatch')
            cp_path=folder/f'checkpoints/{condition}-{suffix}.pt'
            if file_hash(cp_path)!=row['checkpoint_id']:raise ValueError('036 checkpoint changed')
            cp=torch.load(cp_path,map_location='cpu',weights_only=True)
            if (cp['config_hash']!=digest(c) or cp['source_hash']!=r['source_hash'] or cp['bank_sha256']!=m['bank_sha256']
                    or not all(bool(torch.isfinite(v).all()) for v in cp['model'].values())):raise ValueError('036 checkpoint identity/weights mismatch')
        o,t=phases['overfit'],phases['calibrate'];trace_path=folder/f'traces/{condition}-overfit.pt';hp=folder/f'traces/{condition}-history.pt'
        if (o['examples']!=64 or o['horizon']!=4 or o['train_accuracy']!=1. or not 50<=o['steps']<=1500
                or o['depth_counts']!={'1':16,'2':16,'3':16,'4':16}
                or file_hash(trace_path)!=o['measurement']['trace_sha256'] or file_hash(hp)!=o['history_sha256']):
            raise ValueError('Mixed-depth overfit gate/artifacts failed')
        trace=torch.load(trace_path,map_location='cpu',weights_only=True);y=bank['train']['targets'][condition][indices]
        if (not torch.equal(trace['tokens'],bank['train']['tokens'][indices]) or not torch.equal(trace['targets'],y)
                or trace['checkpoint_id']!=o['checkpoint_id'] or trace['logits'].shape!=(64,4,6)
                or not all(bool(torch.isfinite(trace[k]).all()) for k in ('logits','raw_halt_logits'))):raise ValueError('036 trace identity mismatch')
        correct=(trace['logits'].argmax(-1)==y[:,None]).sum(0)
        ce=[float(F.cross_entropy(trace['logits'][:,i],y)) for i in range(4)]
        if correct[-1]!=64 or correct.tolist()!=o['measurement']['correct_by_loop'] or (correct.double()/64).tolist()!=o['measurement']['accuracy_by_loop'] or ce!=o['measurement']['cross_entropy_by_loop']:
            raise ValueError('036 cached overfit metric mismatch')
        history=torch.load(hp,map_location='cpu',weights_only=True);rng=torch.Generator().manual_seed(566)
        for _ in range(o['steps']):torch.randperm(64,generator=rng)
        if (len(history['loss_history'])!=o['steps'] or history['horizon_history']!=[4]*o['steps']
                or not all(math.isfinite(v) for v in history['loss_history']) or not torch.equal(history['index_rng_state'],rng.get_state())):
            raise ValueError('036 overfit schedule mismatch')
        rng=torch.Generator().manual_seed(566)
        for _ in range(520):torch.randperm(1200,generator=rng)
        if (t['cap']!=8 or t['batch_size']!=32 or t['warmup_steps']!=20 or t['measured_steps']!=500 or t['updates']!=520
                or len(t['step_seconds'])!=500 or any(not math.isfinite(v) or v<=0 for v in t['step_seconds'])
                or t['seconds_per_step']!=sum(t['step_seconds'])/500 or t['measured_wall_seconds']!=sum(t['step_seconds'])
                or t['index_rng_state_sha256']!=hashlib.sha256(rng.get_state().numpy().tobytes()).hexdigest()):raise ValueError('036 fresh calibration mismatch')
    if len(set(initial))!=1:raise ValueError('036 fresh initialization mismatch')
    return bank,m


def selection_inputs(data,condition):
    mask=data['depths']<=4
    return data['tokens'][mask],data['targets'][condition][mask]


def smoke_inputs(config,root):
    fixture=copy.deepcopy(config);fixture['seed']=namespace_seed(config['seed'],SMOKE_NAMESPACE)
    bank=build_bank(fixture)
    manifest=root/'runs'/PREPARE/'manifest.jsonl'
    if manifest.exists():
        if file_hash(manifest)!='16bdf3072af328cda5e83a2f0b20f43f923fa9514cf7c409295d43c3696452cd':
            raise ValueError('Real manifest changed during smoke isolation check')
        real_groups={json.loads(line)['group_id'] for line in manifest.read_text().splitlines()}
        if any(real_groups.intersection(bank[p]['groups']) for p in ('train','validation')):
            raise ValueError('Smoke overlaps real composition families')
    return bank


def summarize_depths(logits,targets,depths):
    if logits.shape!=(len(targets),16,6) or depths.shape!=targets.shape or not len(targets) or not bool(((depths>=1)&(depths<=6)).all()) or not bool(torch.isfinite(logits).all()):
        raise ValueError('Finite aligned ID/pseudo-OOD trace required; OOD7–12 sealed')
    def stats(mask):
        x,y=logits[mask],targets[mask];n=len(y)
        return dict(examples=n,loops={str(k):dict(correct=int((x[:,k-1].argmax(-1)==y).sum()),
            accuracy=float((x[:,k-1].argmax(-1)==y).double().mean()),cross_entropy=float(F.cross_entropy(x[:,k-1],y))) for k in LOOPS})
    out=stats(torch.ones(len(targets),dtype=torch.bool));out['by_depth']={str(k):stats(depths==k) for k in sorted(set(depths.tolist()))}
    mask=(depths>=2)&(depths<=4)
    if mask.any():out['composition_2_4']=stats(mask)
    out['trace_executed_loops']=16;out['trace_executed_block_evaluations']=16*len(targets)
    return out


def candidate_passes(conditions):
    return all(conditions[c]['selected']['validation_id']['by_depth'][str(k)]['loops']['8']['accuracy']>=.9 for c in CONDITIONS for k in (1,2,3,4))


def fit(config,bank,condition,run,device):
    t=config['training'];model=model_for(config,device)
    row=run.metrics['conditions'][condition]=dict(initial_parameter_hash=_parameter_hash(model),unique_parameters=sum(p.numel() for p in model.parameters()),progress=[])
    x,y=bank['train']['tokens'],bank['train']['targets'][condition]
    validation=tuple(v.to(device) for v in selection_inputs(bank['validation'],condition));best=float('inf')
    def checkpoint(role,step):
        torch.save(dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},steps=step,condition=condition,
            config_hash=digest(config),source_hash=run.record['source_hash'],bank_sha256=run.metrics['bank_sha256']),run.path/f'checkpoints/{condition}-{role}.pt')
    def check(value):
        nonlocal best
        row['progress'].append(value)
        if value['validation_loss']<best:
            best=value['validation_loss'];row.update(selected_step=value['step'],selected_ce=best);checkpoint('selected',value['step'])
        run.save()
    trained=train_steps(model,x,y.to(device),t['steps'],t['batch_size'],t['learning_rate'],cap=8,seed=config['seed'],
        weight_decay=t['weight_decay'],gradient_clip_norm=t['gradient_clip_norm'],check_every=t['check_every'],callback=check,
        validation=validation,batch_transform=lambda batch,step:batch.to(device))
    checkpoint('final',trained['steps']);hp=run.path/f'traces/{condition}-history.pt'
    torch.save({k:v for k,v in trained.items() if k!='optimizer'},hp)
    row.update(steps=trained['steps'],history_sha256=file_hash(hp),horizon_sequence_sha256=digest(trained['horizon_history']),
        index_rng_state_sha256=hashlib.sha256(trained['index_rng_state'].numpy().tobytes()).hexdigest(),training_seconds=trained['training_seconds'])
    counts=torch.bincount(y,minlength=6);row['constant_baseline']=dict(training_counts=counts.tolist(),selected_class=int(counts.argmax()))
    run.save()


def evaluate(config,bank,condition,run,device):
    arm=run.metrics['conditions'][condition]
    for role in ('selected','final'):
        cp_path=run.path/f'checkpoints/{condition}-{role}.pt';cp=torch.load(cp_path,map_location='cpu',weights_only=True)
        if cp['config_hash']!=digest(config) or cp['source_hash']!=run.record['source_hash'] or cp['bank_sha256']!=run.metrics['bank_sha256'] or cp['condition']!=condition:
            raise ValueError('Pilot checkpoint provenance mismatch')
        model=model_for(config,device);model.load_state_dict(cp['model']);model.eval()
        result=arm[role]=dict(step=cp['steps'],checkpoint_id=file_hash(cp_path))
        for pool,split in (('train','training1–4'),('validation_id','ID1–4'),('pseudo_ood','pseudo-OOD5–6')):
            data=bank['train' if pool=='train' else 'validation'];mask=torch.ones(len(data['tokens']),dtype=torch.bool) if pool=='train' else (data['depths']<=4 if pool=='validation_id' else data['depths']>=5)
            inputs=(data['tokens'][mask],data['targets'][condition][mask]);path=run.path/f'traces/{condition}-{role}-{pool}.pt'
            raw=measure(model,inputs,16,config['training']['batch_size'],path,result['checkpoint_id'])
            trace=torch.load(path,map_location='cpu',weights_only=True)
            result[pool]=summarize_depths(trace['logits'],trace['targets'],data['depths'][mask])
            result[pool].update(split=split,trace_sha256=raw['trace_sha256'],constant_accuracy=float((inputs[1]==arm['constant_baseline']['selected_class']).double().mean()))
        run.save()


def check_smoke(config,root):
    folder=_folder(root,config['composition'].get('pilot_smoke_run'),'pilot smoke');r=json.loads((folder/'run.json').read_text());m=json.loads((folder/'metrics.json').read_text());c=load_config(folder/'config.yaml')
    if (r['status']!='ok' or r['device']!='cpu' or c['stage']!='smoke' or m.get('experiment')!=EXPERIMENT
            or m.get('gate_passed') is not True or m.get('candidate_gate_passed') is not False
            or r['source_hash']!=digest(r['source_files']) or r['config_hash']!=digest(c)
            or any(r['source_files'].get(k)!=v for k,v in source_hashes(SOURCES).items())):raise ValueError('Current pilot CPU smoke required')
    for name,value in r['source_files'].items():
        if file_hash(folder/'source'/name)!=value:raise ValueError('Pilot smoke source snapshot changed')
    for condition in CONDITIONS:
        for role in ('selected','final'):
            row=m['conditions'][condition][role]
            if file_hash(folder/f'checkpoints/{condition}-{role}.pt')!=row['checkpoint_id']:raise ValueError('Pilot smoke checkpoint changed')
            for pool in ('train','validation_id','pseudo_ood'):
                if file_hash(folder/f'traces/{condition}-{role}-{pool}.pt')!=row[pool]['trace_sha256']:raise ValueError('Pilot smoke trace changed')


def run_pilot(config,run,member):
    c=validate_config(config,member);smoke=c['stage']=='smoke'
    run.config=c;run.record.update(config_hash=digest(c),stage=c['stage']);(run.path/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    run.metrics.update(experiment=EXPERIMENT,phase='smoke' if smoke else 'pilot',stage='pilot',split='training/ID/pseudo-OOD',audit_policy=POLICY,
        selection_rule='earliest minimum ID1–4 mean CE at cap8',halting_head_trained=False,conditions={},candidate_gate_passed=False)
    if smoke:
        bank=smoke_inputs(c,run.root)
        run.metrics['smoke_generation_seed']=namespace_seed(c['seed'],SMOKE_NAMESPACE)
    else:
        bank,prepared=preparation(c,run.root);check_smoke(c,run.root)
        run.metrics['preparation_run']=PREPARE
        run.metrics['cap8_equivalent_training_estimate_seconds']=sum(prepared['conditions'][k]['calibrate']['seconds_per_step'] for k in CONDITIONS)*2000
    torch.save(bank,run.path/'bank.pt');run.metrics['bank_sha256']=file_hash(run.path/'bank.pt')
    device=select_device(c['training']['device']);run.record.update(device=str(device),dtype='float32',model_class='StructuredTransformer')
    for name in ('checkpoints','traces'):(run.path/name).mkdir()
    for condition in CONDITIONS:
        print(f'composition pilot: {condition}',flush=True);fit(c,bank,condition,run,device)
    for key in ('initial_parameter_hash','unique_parameters','horizon_sequence_sha256','index_rng_state_sha256','steps'):
        if len({run.metrics['conditions'][k][key] for k in CONDITIONS})!=1:raise ValueError(f'Matched training mismatch: {key}')
    run.metrics['evaluation_order']='both selected/final checkpoints frozen before per-depth cap16 and pseudo-OOD evaluation'
    for condition in CONDITIONS:evaluate(c,bank,condition,run,device)
    run.metrics.update(gate_passed=True,candidate_gate_passed=not smoke and candidate_passes(run.metrics['conditions']),fresh_confirmation_required=True)
    run.record['interpretation']='Supplied-binding matched composition pilot, one seed; depth1 has known visible cue. Per-loop outputs are prefixes of executed16-loop traces, not separate latency runs. Raw halt head untrained.'
    run.record['follow_ups']='Stop after this bounded pilot. ID success requires separate frozen fresh confirmation. No continuation, halting or OOD7–12.'
    return run.metrics
