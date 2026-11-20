"""Readout-only ablation using the existing paired optimizer and train/selection inputs."""
import copy
import json
import math
from types import SimpleNamespace

import torch
import yaml

from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.data.encode import encode, decode
from src.data.generator import generate, namespace_seed, group_id, partition
from src.data.operators import TABLES
from src.data.solver import solve
from src.models.query_readout import QueryReadoutTransformer
from src.multi_query import fit_arm, measure_pairs
from src.query_swap import make_cases
from src.serialization import file_hash, serialize_tokens
from src.runtime import digest, load_config, require_smoke_limits, require_training_machine, seed_all, select_device

EXPERIMENT = 'query_readout_v1'
SOURCE = '20261117-110723-60d6b0a7'
ARMS = ('constant', 'query')
PROTECTED = ('src/multi_query.py', 'src/serialization.py', 'src/query_swap.py', 'src/train.py', 'src/runtime.py',
             'src/models/recurrent.py', 'src/binding_ablation.py', 'src/data/encode.py', 'src/data/solver.py',
             'src/data/generator.py', 'src/data/operators.py')
SOURCES = PROTECTED + ('src/readout.py', 'src/models/query_readout.py', 'scripts/readout.py', 'scripts/run_queue.py')


def validate_config(config, member):
    c = copy.deepcopy(config)
    if c['stage'] == 'smoke':
        require_smoke_limits(c)
        c['conditions'] = ['parallel']
        c['data'].update(train_depths=[1], validation_depths=[1])
        c.setdefault('readout', dict(phase='smoke'))
        c['training'].setdefault('check_every', min(8, c['training']['steps']))
        if set(c['readout']) != {'phase'} or c['readout']['phase'] not in ('smoke', 'calibrate'):
            raise ValueError('Bounded smoke cannot load real evidence or phases')
        if c['readout']['phase'] == 'calibrate' and c['training'].get('fixed_horizon') != 8:
            raise ValueError('Calibration requires fixed cap8')
    q, d, t = c['readout'], c['data'], c['training']
    if (c['conditions'] != ['parallel'] or d['train_depths'] != [1] or d['validation_depths'] != [1]
            or any(type(n) is not int or n < 2 or n % 2 for n in (d['train_examples'],d['validation_examples'],t['batch_size']))
            or t['batch_size'] > d['train_examples'] or t['dtype'] != 'float32' or t['max_steps'] != 8):
        raise ValueError('Depth-one paired rows and even bounded minibatches required')
    if c['stage'] != 'smoke':
        expected_model = dict(width=128, attention_heads=4, ffn_width=512, shared_layers_per_loop=1,
                              input_injection=True, recurrence_index_embedding=False, dropout=0.)
        if (c['stage'] != 'readout' or q['phase'] not in ('preflight','prepare','pilot') or q.get('source_run') != SOURCE
                or c['seed'] != 566 or c['model'] != expected_model or d['train_examples'] != 2400 or d['validation_examples'] != 800):
            raise ValueError('Frozen readout source/model/data mismatch')
        expected = dict(device='mps', dtype='float32', batch_size=32, optimizer='adamw', learning_rate=.0003,
                        weight_decay=.01, gradient_clip_norm=1., max_steps=8, cpu_threads=1)
        if any(t.get(k) != v for k,v in expected.items()) or t.get('fixed_horizon') is not None:
            raise ValueError('Frozen readout optimization settings mismatch')
        if q['phase'] in ('preflight','prepare') and t['steps'] != 0:
            raise ValueError('Preparation uses fixed overfit/calibration bounds, not a pilot budget')
        if q['phase'] == 'pilot' and (q.get('budget_frozen') is not True or q.get('budget') != dict(
                steps=t['steps'], check_every=t.get('check_every'), prepare_run=q.get('prepare_run'))):
            raise ValueError('Pilot budget requires fresh readout calibration')
        if q['phase'] != 'preflight': require_training_machine(member)
    if q['phase'] in ('smoke','pilot') and (type(t['steps']) is not int or t['steps'] < 1
            or type(t.get('check_every')) is not int or not 1 <= t['check_every'] <= t['steps']
            or t.get('fixed_horizon') is not None):
        raise ValueError('Sampled horizons and bounded validation schedule required')
    return c


def validate_inputs(bank, config):
    if set(bank['pools']) != {'train','selection'}: raise ValueError('Only train/selection inputs permitted')
    groups = set()
    for pool,count in [('train',config['data']['train_examples']),('selection',config['data']['validation_examples'])]:
        data = bank['pools'][pool]; x,y = data['tokens'],data['targets']
        if (x.dtype != torch.int64 or y.dtype != torch.int64 or x.shape != (count//2,2,100) or y.shape != (count//2,2)
                or not torch.equal(x[:,0,:96],x[:,1,:96]) or not bool((y[:,0] != y[:,1]).all())):
            raise ValueError('Malformed or non-contrasting query pairs')
        for rows,labels in zip(x.tolist(),y.tolist()):
            group = group_id(decode(rows[0])['edges'])
            if group in groups or partition(group) != ('train' if pool == 'train' else 'validation'):
                raise ValueError('Repeated group or incorrect partition')
            groups.add(group)
            if [i for i,(a,b) in enumerate(zip(*rows)) if a != b] != [97,98]:
                raise ValueError('Pair must change only both endpoints')
            for row,label in zip(rows,labels):
                for table in TABLES.values():
                    answer,path = solve(decode(row),table)
                    if answer != label or len(path) != 1: raise ValueError('Invalid pair gold/path')


def identity(bank):
    return digest(dict(source_inputs=bank['source_inputs'], pools={p:{k:v.tolist() for k,v in d.items()}
                       for p,d in bank['pools'].items()}))


def smoke_bank(config):
    bank = dict(pools={}, source_inputs={})
    for pool,count in [('train',config['data']['train_examples']),('selection',config['data']['validation_examples'])]:
        rows,labels,seen,candidate = [],[],set(),0
        while len(rows) < count//2:
            if candidate >= 100*count: raise RuntimeError('Smoke family generation exhausted')
            seed = namespace_seed(config['seed'],f'readout-smoke-v1:{pool}:{candidate}'); candidate += 1
            item = generate(1,seed,'train' if pool == 'train' else 'validation')['parallel']
            group = item['audit']['group_id']
            if group in seen: continue
            cases,_ = make_cases(torch.tensor([encode(item['visible'])]),torch.tensor([item['target']]),config['seed'])
            if not cases: continue
            case = cases[0]
            rows.append([case['original_tokens'],case['swapped_tokens']]); labels.append([case['original_target'],case['swapped_target']])
            seen.add(group)
        bank['pools'][pool] = dict(tokens=torch.tensor(rows),targets=torch.tensor(labels))
    validate_inputs(bank,config)
    return bank


def source_bank(config, root):
    folder = _folder(root,config['readout']['source_run'],'source pilot')
    record = json.loads((folder/'run.json').read_text()); m = json.loads((folder/'metrics.json').read_text())
    prior = load_config(folder/'config.yaml')
    if (record['status'] != 'ok' or m.get('experiment') != 'multi_query_v1' or m.get('phase') != 'pilot'
            or record['config_hash'] != digest(prior) or record['source_hash'] != digest(record['source_files'])
            or any(prior[k] != config[k] for k in ('seed','data','model','conditions'))
            or any(record['source_files'].get(k) != v for k,v in source_hashes(PROTECTED).items())):
        raise ValueError('Source pilot or protected implementation mismatch')
    for name,value in record['source_files'].items():
        if file_hash(folder/'source'/name) != value: raise ValueError('Source snapshot mismatch')
    bank = dict(pools={},source_inputs={})
    # These two paths are deliberate: consumed acceptance traces are never opened.
    for pool in ('train','selection'):
        path = folder/f'traces/multi-selected-{pool}.pt'
        expected = m['arms']['multi']['selected'][pool]['trace_sha256']
        if file_hash(path) != expected: raise ValueError('Source input trace mismatch')
        trace = torch.load(path,map_location='cpu',weights_only=True)
        if trace['checkpoint_id'] != m['arms']['multi']['selected']['checkpoint_id']:
            raise ValueError('Source checkpoint role mismatch')
        bank['pools'][pool] = dict(tokens=trace['tokens'].reshape(-1,2,100),targets=trace['targets'].reshape(-1,2))
        bank['source_inputs'][str(path.relative_to(root))] = expected
    validate_inputs(bank,config)
    return bank


def evidence(config, root, run_id, phase):
    folder = _folder(root,run_id,phase)
    r = json.loads((folder/'run.json').read_text()); m = json.loads((folder/'metrics.json').read_text()); prior = load_config(folder/'config.yaml')
    if (r['status'] != 'ok' or m.get('experiment') != EXPERIMENT or m.get('phase') != phase or m.get('gate_passed') is not True
            or r['config_hash'] != digest(prior) or r['source_hash'] != digest(r['source_files'])
            or any(r['source_files'].get(k) != v for k,v in source_hashes(SOURCES).items())):
        raise ValueError('Failed, missing or stale readout evidence')
    for name,value in r['source_files'].items():
        if file_hash(folder/'source'/name) != value: raise ValueError('Readout snapshot mismatch')
    if phase == 'smoke':
        if prior['stage'] != 'smoke': raise ValueError('Require bounded CPU smoke')
    elif (prior['stage'] != 'readout' or any(prior[k] != config[k] for k in ('seed','data','model','conditions'))
          or prior['readout']['source_run'] != config['readout']['source_run']):
        raise ValueError('Readout prerequisite config mismatch')
    return folder,r,m,prior


def check_smoke(config, root):
    _,_,m,_ = evidence(config,root,config['readout'].get('smoke_run'),'smoke')
    if set(m.get('phases',{}).get('smoke',{})) != set(ARMS): raise ValueError('Both smoke arms required')


def frozen_inputs(config, root):
    folder,_,m,_ = evidence(config,root,config['readout'].get('preflight_run'),'preflight')
    if m.get('model_executions') != 0 or file_hash(folder/'inputs.pt') != m['inputs_sha256']:
        raise ValueError('Input preflight mismatch')
    bank = torch.load(folder/'inputs.pt',map_location='cpu',weights_only=True)
    if identity(bank) != m['bank_identity']: raise ValueError('Input identity mismatch')
    required = {f'runs/{SOURCE}/traces/multi-selected-{pool}.pt' for pool in ('train','selection')}
    if set(bank['source_inputs']) != required:
        raise ValueError('Frozen inputs require exact train/selection source references')
    for name,value in bank['source_inputs'].items():
        if name not in (f'runs/{SOURCE}/traces/multi-selected-train.pt',f'runs/{SOURCE}/traces/multi-selected-selection.pt'):
            raise ValueError('Unexpected source pool')
        if file_hash(root/name) != value: raise ValueError('Source input changed')
    validate_inputs(bank,config)
    return bank


def resolved_config(config, arm, phase):
    c = copy.deepcopy(config)
    c['readout']['arm'] = arm
    c['multi_query'] = dict(phase=phase)
    if config['stage'] != 'smoke':
        if phase == 'overfit': c['training'].update(steps=1500,check_every=50,fixed_horizon=4,learning_rate=.003)
        elif phase == 'calibrate': c['training'].update(steps=500,warmup_steps=20,fixed_horizon=8,learning_rate=.0003)
    return c


def model_for(config, arm, device):
    seed_all(config['seed'],config['training']['cpu_threads'])
    m = config['model']
    return QueryReadoutTransformer(m['width'],m['attention_heads'],m['ffn_width'],m['dropout'],arm).to(device)


def run_phase(config, bank, phase, run, device):
    results = run.metrics.setdefault('phases',{}).setdefault(phase,{})
    for arm in ARMS:
        c = resolved_config(config,arm,phase); model = model_for(c,arm,device)
        path = run.path/phase/arm
        for name in ('checkpoints','traces'): (path/name).mkdir(parents=True,exist_ok=True)
        (path/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        result = results[arm] = dict(initial_parameter_hash=_parameter_hash(model), unique_parameters=sum(p.numel() for p in model.parameters()),resolved_config_hash=digest(c))
        # Reuse the paired optimizer's multi-question policy, with isolated variant artifacts and provenance.
        child = SimpleNamespace(path=path, record=run.record, metrics=dict(arms={'multi':result},bank_identity=run.metrics['bank_identity']),save=run.save)
        print(f'readout {phase}: {arm}',flush=True)
        fit_arm(model,bank,c,'multi',child)
        run.save()
    keys = ['initial_parameter_hash','unique_parameters'] + ([] if phase == 'overfit' else ['schedule_hash','updates','presented_rows'])
    if any(results['constant'][k] != results['query'][k] for k in keys): raise ValueError('Readout arm mismatch')
    if phase == 'overfit' and any(r.get('train_accuracy') != 1. or r.get('distinct_queries') != 64 for r in results.values()):
        raise RuntimeError('Readout overfit failed; stop before calibration')


def check_prepare(config, root):
    folder,r,m,prior = evidence(config,root,config['readout'].get('prepare_run'),'prepare')
    if r['device'] != 'mps' or r['dtype'] != 'float32' or prior['readout']['preflight_run'] != config['readout']['preflight_run']:
        raise ValueError('Preparation device or inputs mismatch')
    for phase in ('overfit','calibrate'):
        results = m['phases'][phase]
        if set(results) != set(ARMS): raise ValueError('Both preparation arms required')
        for arm,row in results.items():
            path = folder/phase/arm
            resolved = load_config(path/'config.yaml')
            if resolved != resolved_config(prior,arm,phase) or digest(resolved) != row['resolved_config_hash']:
                raise ValueError('Resolved phase/variant config mismatch')
            hp = path/'traces/multi-history.pt'
            if file_hash(hp) != row['history_sha256']: raise ValueError('Preparation history changed')
            history = torch.load(hp,map_location='cpu',weights_only=True)
            if len(history) != row['updates'] or any(h['step'] != i+1 or h['horizon'] != (4 if phase=='overfit' else 8)
                    or len(h['family_indices']) != 16 or len(set(h['family_indices'])) != 16
                    or any(type(j) is not int or not 0 <= j < (32 if phase=='overfit' else 1200) for j in h['family_indices'])
                    or not math.isfinite(h['loss']) for i,h in enumerate(history)):
                raise ValueError('Preparation update history malformed')
            if digest([{k:h[k] for k in ('step','family_indices','horizon')} for h in history]) != row['schedule_hash']:
                raise ValueError('Preparation schedule mismatch')
            if phase == 'overfit':
                if row.get('train_accuracy') != 1. or row.get('presented_examples') != 64 or row.get('distinct_queries') != 64:
                    raise ValueError('64distinct-question overfit required')
                cp_path=path/'checkpoints/multi-final.pt'; tp=path/'traces/multi-overfit.pt'
                if file_hash(cp_path) != row['checkpoint_id'] or file_hash(tp) != row['trace_sha256']: raise ValueError('Overfit artifact changed')
                cp=torch.load(cp_path,map_location='cpu',weights_only=True);trace=torch.load(tp,map_location='cpu',weights_only=True)
                if (cp['config_hash'] != digest(resolved) or cp['source_hash'] != r['source_hash'] or cp['bank_identity'] != m['bank_identity']
                        or trace['checkpoint_id'] != row['checkpoint_id'] or not bool(torch.isfinite(trace['logits']).all())
                        or int((trace['logits'][:,3].argmax(-1)==trace['targets']).sum()) != 64): raise ValueError('Overfit metadata/answers mismatch')
            else:
                times=row['step_seconds']
                if (row['warmup_steps'] != 20 or row['measured_steps'] != 500 or len(history) != 520 or len(times) != 500
                        or any(not math.isfinite(v) or v <= 0 for v in times)
                        or not math.isclose(row['seconds_per_step'],sum(times)/500,rel_tol=1e-12)
                        or list((path/'checkpoints').glob('*.pt'))): raise ValueError('Fresh calibration incomplete')
        if any(results['constant'][k] != results['query'][k] for k in ('initial_parameter_hash','unique_parameters')):
            raise ValueError('Preparation initialization mismatch')
        if phase == 'calibrate' and results['constant']['schedule_hash'] != results['query']['schedule_hash']:
            raise ValueError('Calibration schedules differ')
    if any(m['phases']['overfit'][a]['initial_parameter_hash'] != m['phases']['calibrate'][a]['initial_parameter_hash'] for a in ARMS):
        raise ValueError('Calibration must reset weights')


def evaluate_screen(config, bank, run, device, phase):
    run.metrics['selection_evaluation_order'] = 'after both selected checkpoints frozen'
    results=run.metrics['phases'][phase]
    for arm,result in results.items():
        c=resolved_config(config,arm,phase);path=run.path/phase/arm
        for role in ('selected','final'):
            cp_path=path/f'checkpoints/multi-{role}.pt'; cp=torch.load(cp_path,map_location='cpu',weights_only=True)
            if cp['config_hash'] != digest(c) or cp['source_hash'] != run.record['source_hash'] or cp['bank_identity'] != run.metrics['bank_identity']:
                raise ValueError('Readout checkpoint variant/provenance mismatch')
            model=model_for(c,arm,device);model.load_state_dict(cp['model']);model.eval();cp_id=file_hash(cp_path)
            row=result[role]=dict(step=cp['steps'],checkpoint_id=cp_id,selection_views={})
            row['train']=measure_pairs(model,bank['pools']['train'],8,c['training']['batch_size'],path/f'traces/{role}-train.pt',cp_id)
            original=bank['pools']['selection']
            for view in ('original','entity_names','edge_order'):
                data=dict(original)
                if view != 'original':
                    seed=namespace_seed(c['seed'],f'readout-selection:{view}')
                    data['tokens']=torch.stack([serialize_tokens(original['tokens'][:,j],seed,rename=view=='entity_names',reorder=view=='edge_order') for j in (0,1)],dim=1)
                row['selection_views'][view]=measure_pairs(model,data,16 if view=='original' else 8,c['training']['batch_size'],path/f'traces/{role}-selection-{view}.pt',cp_id)
            run.save()
        counts=torch.bincount(bank['pools']['train']['targets'].flatten(),minlength=6);label=int(counts.argmax())
        result['constant_baseline']=dict(training_counts=counts.tolist(),selected_class=label,selection_accuracy=float((bank['pools']['selection']['targets']==label).double().mean()))
    candidate=choose_candidate(results,config['stage']=='smoke')
    run.metrics.update(candidate_gate_passed=candidate is not None,candidate_arm=candidate,confirmation_required=True)


def choose_candidate(results, smoke):
    for result in results.values():
        selected=result['selected']
        result['selection_gate_passed']=not smoke and selected['train']['both_correct_rate'] >= .9 and all(v['both_correct_rate'] >= .9 for v in selected['selection_views'].values())
    candidates=[a for a in ARMS if results[a]['selection_gate_passed']]
    return min(candidates,key=lambda a:(-min(v['both_correct_rate'] for v in results[a]['selected']['selection_views'].values()),results[a]['selected_ce'],a)) if candidates else None


def run_readout(config, run, member):
    config=validate_config(config,member);run.config=config;run.record.update(config_hash=digest(config),stage=config['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    phase=config['readout']['phase'];run.metrics.update(experiment=EXPERIMENT,phase=phase,stage='pilot',split='ID')
    if config['stage']=='smoke': bank=smoke_bank(config)
    elif phase=='preflight': bank=source_bank(config,run.root)
    else:
        check_smoke(config,run.root)
        bank=frozen_inputs(config,run.root)
        if phase=='pilot': check_prepare(config,run.root)
    run.metrics.update(bank_identity=identity(bank),source_inputs=bank['source_inputs'],
        pools={p:dict(families=len(d['tokens']),query_rows=d['targets'].numel()) for p,d in bank['pools'].items()})
    if phase=='preflight':
        torch.save(bank,run.path/'inputs.pt');run.metrics.update(inputs_sha256=file_hash(run.path/'inputs.pt'),model_executions=0,optimizer_steps=0,gate_passed=True)
        run.record.update(device='cpu',dtype='float32',interpretation='Train/selection input verification only; no acceptance traces loaded and no model execution.')
        return run.metrics
    device=select_device(config['training']['device']);run.record.update(device=str(device),dtype='float32',model_class='QueryReadoutTransformer')
    for current in (('overfit','calibrate') if phase=='prepare' else (phase,)):
        run_phase(config,bank,current,run,device)
    if phase in ('smoke','pilot'): evaluate_screen(config,bank,run,device,phase)
    run.metrics['gate_passed']=True
    run.record['interpretation']='Matched readout diagnostic; preparation is mechanical, selection screen is not untouched confirmation.'
    run.record['follow_ups']='Review this phase. Fresh calibration before pilot budget. Either-arm screen success needs fresh confirmation; both-arm failure stops this branch for project go/no-go. No OOD.'
    return run.metrics
