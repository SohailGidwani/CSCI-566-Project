"""Matched S3/Latin mixed-depth preparation; no pilot or held-out inference."""
import copy
import json
from collections import Counter

import torch
import yaml
from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.data.encode import encode, decode
from src.data.generator import generate, namespace_seed, group_id, partition, VERSION
from src.data.operators import TABLES, table_hash
from src.data.solver import solve
from src.runtime import LEAD, digest, load_config, require_smoke_limits, require_training_machine, select_device
from src.serialization import file_hash, measure, calibrate_arm
from src.structured import model_for, SOURCES as STRUCTURED_SOURCES
from src.train import train_steps

EXPERIMENT='structured_composition_v1'
CONDITIONS=('parallel','sequential')
NAMESPACE='structured-composition-v1'
POLICY='retain_visible_depth1_cue_report_separately'
SOURCES=STRUCTURED_SOURCES+('src/structured_composition.py','scripts/structured_composition.py')
# Exact reviewed historical records; new queue routing does not invalidate unchanged numerical sources.
PREREQUISITES={
    '20261118-210158-b3642ee4': ('2e8799ba7aa210239bc66e6bec414967ed2fa606b5d723b08aa9ba4de25d721d','946e793ef84a14909cd3c6e440f5291dde691556914426c9fe088f2ce1545360'),
    '20261119-121842-6ff8f7dd': ('3a66cacbf99f84f98140a20d1ba775fce21551f58d11e2165374119463927226','75943b09096f1fdc3119f3e49b2311d82e4ed9a5ec072c2851000497ac9d9a18'),
}


def validate_config(config,member):
    c=copy.deepcopy(config);smoke=c['stage']=='smoke';d,t=c['data'],c['training']
    if smoke:
        require_smoke_limits(c)
        t['device']='cpu'
        q=c.setdefault('composition',dict(phase='smoke'))
        if set(q)!={'phase'} or q['phase'] not in ('smoke','preflight'):
            raise ValueError('Smoke cannot activate real phases or evidence')
        if any(type(k) is not int or not 1<=k<=6 for key in ('train_depths','validation_depths') for k in d[key]):
            raise ValueError('Depths7–12 stay sealed')
        d.update(train_depths=[1,2,3,4],validation_depths=[1,2,3,4,5,6])
    else:
        q=c['composition']
        if (c['stage']!='structured_composition' or q['phase'] not in ('preflight','prepare')
                or q.get('audit_policy')!=POLICY or q.get('presentation')!='fixed' or c['seed']!=566
                or d['train_depths']!=[1,2,3,4] or d['validation_depths']!=[1,2,3,4,5,6]
                or d['train_examples']!=1200 or d['validation_examples']!=600
                or c['model']!=dict(width=128,attention_heads=4,ffn_width=512,shared_layers_per_loop=1,input_injection=True,recurrence_index_embedding=False,dropout=0.)):
            raise ValueError('Frozen composition preparation protocol required; pilot inactive')
        expected=dict(device='mps',dtype='float32',batch_size=32,optimizer='adamw',learning_rate=.0003,
                      weight_decay=.01,gradient_clip_norm=1.,max_steps=8,steps=0,cpu_threads=1)
        if any(t.get(k)!=v for k,v in expected.items()) or t.get('fixed_horizon') is not None:
            raise ValueError('Frozen preparation optimization mismatch')
        if member!=LEAD:raise PermissionError('Real preparation belongs to Sohail')
        if q['phase']=='prepare':require_training_machine(member)
    if (c['conditions']!=list(CONDITIONS) or t['dtype']!='float32' or t['max_steps']!=8
            or any(d.get(k)!=v for k,v in dict(nodes=24,edges=32,classes=6,sequence_length=100).items())
            or any(type(d[k]) is not int or d[k]<n or d[k]%n for k,n in (('train_examples',4),('validation_examples',6)))
            or t['batch_size']>d['train_examples']):
        raise ValueError('Balanced grouped depths, both operators and FP32 cap8 required')
    return c


def prerequisites(root):
    results={}
    numerical=tuple(p for p in STRUCTURED_SOURCES if p!='scripts/run_queue.py')
    for rid,(record_hash,metrics_hash) in PREREQUISITES.items():
        folder=_folder(root,rid,'prerequisite')
        if file_hash(folder/'run.json')!=record_hash or file_hash(folder/'metrics.json')!=metrics_hash:
            raise ValueError('Historical confirmation/audit evidence changed')
        r=json.loads((folder/'run.json').read_text());m=json.loads((folder/'metrics.json').read_text())
        if r['status']!='ok' or r['config_hash']!=digest(load_config(folder/'config.yaml')) or r['source_hash']!=digest(r['source_files']):
            raise ValueError('Historical record/config mismatch')
        checked=numerical if 'confirmation_gate_passed' in m else ('src/structured_audit.py','src/audit.py',*tuple(p for p in numerical if p.startswith('src/data/')))
        if any(r['source_files'].get(k)!=v for k,v in source_hashes(checked).items()):
            raise ValueError('Historical numerical source changed; new evidence needed')
        for name,value in r['source_files'].items():
            if file_hash(folder/'source'/name)!=value:raise ValueError('Historical source archive changed')
        if 'confirmation_gate_passed' in m:
            if not m['confirmation_gate_passed'] or m['optimizer_steps']!=0:raise ValueError('Fresh retrieval prerequisite failed')
        elif m['gate']['all_depths_passed'] or not m['gate']['multi_edge_passed'] or m['gate']['training_authorized']:
            raise ValueError('Known full-depth failure and conditional screen must remain explicit')
        results[rid]=dict(record_sha256=record_hash,metrics_sha256=metrics_hash)
    return results


def build_bank(config):
    pools={};manifest=[];seen=set();d=config['data']
    for pool,split in (('train','train'),('validation','validation')):
        n=d[f'{pool}_examples'];depths=d[f'{pool}_depths'];rows=[]
        print(f'composition inputs: {n} {pool} families',flush=True)
        for i in range(n):
            depth=depths[i%len(depths)];seed=namespace_seed(config['seed'],f'{NAMESPACE}:{pool}:{i}')
            pair=generate(depth,seed,split);reference=pair['parallel'];group=reference['audit']['group_id']
            if group in seen:raise ValueError('Duplicate group; do not silently change the frozen sampling')
            seen.add(group)
            if any(pair[k]['visible']!=reference['visible'] for k in CONDITIONS):raise ValueError('Unpaired operator inputs')
            rows.append(pair)
            manifest.append(dict(pool=pool,split=split,depth=depth,group_id=group,generator_seed=seed,example_id=reference['audit']['example_id']))
        pools[pool]=dict(tokens=torch.tensor([encode(p['parallel']['visible']) for p in rows],dtype=torch.long),
            targets={k:torch.tensor([p[k]['target'] for p in rows],dtype=torch.long) for k in CONDITIONS},
            depths=torch.tensor([p['parallel']['audit']['depth'] for p in rows],dtype=torch.long),
            groups=[p['parallel']['audit']['group_id'] for p in rows])
    bank=dict(**pools,manifest=manifest,generator_version=VERSION,tables={k:table_hash(TABLES[k]) for k in CONDITIONS})
    validate_bank(bank,config)
    return bank


def validate_bank(bank,config):
    if set(bank)!={'train','validation','manifest','generator_version','tables'} or bank['generator_version']!=VERSION or bank['tables']!={k:table_hash(TABLES[k]) for k in CONDITIONS}:
        raise ValueError('Bank schema/generator/operator mismatch')
    seen=set();offset=0
    for pool in ('train','validation'):
        data=bank[pool];n=config['data'][f'{pool}_examples'];depths=config['data'][f'{pool}_depths']
        if (set(data)!={'tokens','targets','depths','groups'} or set(data['targets'])!=set(CONDITIONS)
                or data['tokens'].shape!=(n,100) or data['tokens'].dtype!=torch.long
                or data['depths'].shape!=(n,) or data['depths'].dtype!=torch.long or len(data['groups'])!=n
                or Counter(data['depths'].tolist())!={k:n//len(depths) for k in depths}
                or any(y.shape!=(n,) or y.dtype!=torch.long for y in data['targets'].values())):
            raise ValueError('Balanced bank shape/depth/label mismatch')
        for i,x in enumerate(data['tokens']):
            visible=decode(x.tolist());group=group_id(visible['edges']);row=bank['manifest'][offset+i]
            if (group in seen or group!=data['groups'][i] or partition(group)!=pool
                    or row['pool']!=pool or row['split']!=pool or row['group_id']!=group or row['depth']!=int(data['depths'][i])):
                raise ValueError('Grouped split or manifest mismatch')
            seen.add(group)
            for name in CONDITIONS:
                answer,path=solve(visible,TABLES[name])
                if answer!=int(data['targets'][name][i]) or len(path)!=int(data['depths'][i]):
                    raise ValueError('Independent solver label/depth mismatch')
        offset+=n
    if len(bank['manifest'])!=offset:raise ValueError('Manifest size mismatch')


def overfit_indices(bank,count=64):
    depth=bank['train']['depths']
    indices=torch.cat([torch.where(depth==k)[0][:count//4] for k in (1,2,3,4)])
    if len(indices)!=count:raise ValueError('Need balanced overfit examples at all trained depths')
    return indices


def evidence(root,rid,phase):
    folder=_folder(root,rid,phase);r=json.loads((folder/'run.json').read_text());m=json.loads((folder/'metrics.json').read_text());c=load_config(folder/'config.yaml')
    if (r['status']!='ok' or m.get('experiment')!=EXPERIMENT or m.get('phase')!=phase or m.get('gate_passed') is not True
            or r['config_hash']!=digest(c) or r['source_hash']!=digest(r['source_files'])
            or any(r['source_files'].get(k)!=v for k,v in source_hashes(SOURCES).items())):
        raise ValueError('Missing, failed or stale composition evidence')
    for name,value in r['source_files'].items():
        if file_hash(folder/'source'/name)!=value:raise ValueError('Composition archive mismatch')
    return folder,m,c


def check_smoke(config,root):
    folder,m,c=evidence(root,config['composition'].get('smoke_run'),'smoke')
    record=json.loads((folder/'run.json').read_text())
    if c['stage']!='smoke' or record['device']!='cpu' or m.get('heldout_predictions')!=0 or set(m.get('conditions',{}))!=set(CONDITIONS):
        raise ValueError('Both-operator CPU smoke required')
    initial=[]
    for condition in CONDITIONS:
        phases=m['conditions'][condition]
        for phase,suffix in (('overfit','overfit'),('calibrate','calibration')):
            row=phases[phase];initial.append(row['initial_parameter_hash'])
            path=folder/f'checkpoints/{condition}-{suffix}.pt'
            if file_hash(path)!=row['checkpoint_id']:raise ValueError('Smoke checkpoint changed')
            cp=torch.load(path,map_location='cpu',weights_only=True)
            if not all(bool(torch.isfinite(v).all()) for v in cp['model'].values()):raise ValueError('Nonfinite smoke checkpoint')
        trace_path=folder/f'traces/{condition}-overfit.pt'
        if file_hash(trace_path)!=phases['overfit']['measurement']['trace_sha256']:raise ValueError('Smoke trace changed')
        trace=torch.load(trace_path,map_location='cpu',weights_only=True)
        if not all(bool(torch.isfinite(trace[k]).all()) for k in ('logits','raw_halt_logits')):raise ValueError('Nonfinite smoke trace')
        timing=phases['calibrate']
        if timing['measured_steps']!=c['training']['steps'] or not all(0<v<float('inf') for v in timing['step_seconds']):
            raise ValueError('Incomplete smoke calibration')
    if len(set(initial))!=1:raise ValueError('Smoke initialization mismatch')


def preparation_inputs(config,root):
    check_smoke(config,root)
    folder,m,c=evidence(root,config['composition'].get('preflight_run'),'preflight')
    if (any(c[k]!=config[k] for k in ('data','model','seed','conditions')) or m.get('model_executions')!=0
            or m.get('optimizer_steps')!=0 or file_hash(folder/'bank.pt')!=m['bank_sha256']
            or file_hash(folder/'manifest.jsonl')!=m['manifest_sha256']):
        raise ValueError('Frozen composition input evidence mismatch')
    bank=torch.load(folder/'bank.pt',map_location='cpu',weights_only=True);validate_bank(bank,config)
    if bank['manifest']!=[json.loads(line) for line in (folder/'manifest.jsonl').read_text().splitlines()]:
        raise ValueError('Saved manifest differs from bank')
    return bank


def overfit(model,bank,config,condition,run,result):
    smoke=config['stage']=='smoke';t=config['training'];device=next(model.parameters()).device
    indices=overfit_indices(bank,min(64,len(bank['train']['tokens'])) if smoke else 64)
    x=bank['train']['tokens'][indices];y=bank['train']['targets'][condition][indices]
    def progress(check):
        result.setdefault('progress',[]).append(check)
        run.save()
    trained=train_steps(model,x.to(device),y.to(device),t['steps'],t['batch_size'],t['learning_rate'],
        cap=8,fixed_horizon=4,seed=config['seed'],weight_decay=t['weight_decay'],gradient_clip_norm=t['gradient_clip_norm'],
        check_every=t['check_every'],callback=progress)
    path=run.path/f'checkpoints/{condition}-overfit.pt'
    torch.save(dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},steps=trained['steps'],
        condition=condition,config_hash=digest(config),source_hash=run.record['source_hash'],bank_sha256=run.metrics['bank_sha256']),path)
    torch.save({k:v for k,v in trained.items() if k!='optimizer'},run.path/f'traces/{condition}-history.pt')
    model.eval();measured=measure(model,(x,y),4,t['batch_size'],run.path/f'traces/{condition}-overfit.pt',file_hash(path))
    return dict(steps=trained['steps'],examples=len(x),horizon=4,train_accuracy=measured['accuracy_by_loop'][3],
                depth_counts=dict(Counter(bank['train']['depths'][indices].tolist())),checkpoint_id=file_hash(path),measurement=measured,
                history_sha256=file_hash(run.path/f'traces/{condition}-history.pt'))


def run_composition(config,run,member):
    c=validate_config(config,member);phase=c['composition']['phase'];smoke=c['stage']=='smoke'
    run.config=c;run.record.update(config_hash=digest(c),stage=c['stage']);(run.path/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    run.metrics.update(experiment=EXPERIMENT,phase=phase,stage='pilot',split='training_only',heldout_predictions=0,
                       audit_policy=POLICY,presentation_policy='fixed paired inputs; no presentation augmentation',preparation_gate_passed=False)
    if not smoke:run.metrics['prerequisites']=prerequisites(run.root)
    bank=preparation_inputs(c,run.root) if phase=='prepare' else build_bank(c)
    torch.save(bank,run.path/'bank.pt');(run.path/'manifest.jsonl').write_text(''.join(json.dumps(row,sort_keys=True)+'\n' for row in bank['manifest']))
    run.metrics.update(bank_sha256=file_hash(run.path/'bank.pt'),manifest_sha256=file_hash(run.path/'manifest.jsonl'),generator_version=VERSION,tables=bank['tables'],
                       depth_counts={p:dict(Counter(bank[p]['depths'].tolist())) for p in ('train','validation')})
    if phase=='preflight':
        run.record.update(device='cpu',dtype='int64',interpretation='Frozen mixed-depth paired inputs and independent golds only; no model execution.')
        run.metrics.update(model_executions=0,optimizer_steps=0,gate_passed=True);return run.metrics
    device=select_device(c['training']['device']);run.record.update(device=str(device),dtype='float32',model_class='StructuredTransformer')
    for folder in ('checkpoints','traces'):(run.path/folder).mkdir()
    run.metrics['conditions']={k:{} for k in CONDITIONS};initial=[]
    # Both overfit gates must pass before either fresh calibration begins.
    for current in ('overfit','calibrate'):
        for condition in CONDITIONS:
            model=model_for(c,device);row=run.metrics['conditions'][condition][current]=dict(initial_parameter_hash=_parameter_hash(model),unique_parameters=sum(p.numel() for p in model.parameters()))
            initial.append(row['initial_parameter_hash']);print(f'composition {condition} {current}',flush=True)
            resolved=copy.deepcopy(c)
            resolved['training'].update(steps=c['training']['steps'] if smoke else (1500 if current=='overfit' else 500),
                check_every=min(8,c['training']['steps']) if smoke else 50,
                learning_rate=.003 if current=='overfit' else .0003,fixed_horizon=4 if current=='overfit' else 8)
            if current=='calibrate':resolved['training']['warmup_steps']=1 if smoke else 20
            (run.path/f'{condition}-{current}-config.yaml').write_text(yaml.safe_dump(resolved,sort_keys=False))
            row['resolved_config_hash']=digest(resolved)
            if current=='overfit':
                row.update(overfit(model,bank,resolved,condition,run,row));run.save()
                if not smoke and row['train_accuracy']!=1.:raise RuntimeError(f'{condition} mixed-depth overfit failed; calibration blocked')
            else:
                calibrate_arm(model,(bank['train']['tokens'],bank['train']['targets'][condition]),resolved,'fixed',run,row)
                row.update(updates=row['warmup_steps']+row['measured_steps'],batch_policy='fresh sampled CPU source batch; fixed presentations; transfer, forward, backward and optimizer timed')
                path=run.path/f'checkpoints/{condition}-calibration.pt'
                if not all(bool(torch.isfinite(v).all()) for v in model.state_dict().values()):raise FloatingPointError('Nonfinite calibrated weights')
                torch.save(dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},condition=condition,config_hash=digest(resolved),source_hash=run.record['source_hash'],bank_sha256=run.metrics['bank_sha256']),path)
                row['checkpoint_id']=file_hash(path)
            run.save()
    if len(set(initial))!=1 or len({run.metrics['conditions'][k]['calibrate']['index_rng_state_sha256'] for k in CONDITIONS})!=1:
        raise ValueError('Matched fresh initialization/sampling violated')
    run.metrics.update(gate_passed=True,preparation_gate_passed=not smoke,
        optimizer_steps=sum(row.get('steps',row.get('updates',0)) for phases in run.metrics['conditions'].values() for row in phases.values()))
    run.record['interpretation']='Mechanical mixed-depth fit and fresh calibration only; full-depth audit failure retained. No held-out learning or operator compute claim.'
    run.record['follow_ups']='Inspect both overfit gates and measured timing before choosing one pilot budget; OOD7–12 sealed.'
    return run.metrics
