"""Separate ordered-relation auxiliary: training-only preparation, never graph inputs."""
import copy
import hashlib
import itertools
import json
from collections import Counter

import torch
import yaml
from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.data.operators import TABLES, fold, table_hash
from src.runtime import LEAD, digest, load_config, require_smoke_limits, require_training_machine, select_device
from src.serialization import build_model, file_hash, measure, calibrate_arm
from src.train import train_steps

EXPERIMENT = 'sequence-fold-v1'
CONDITIONS = ('parallel', 'sequential')
SOURCES = ('src/sequence_diagnostic.py', 'scripts/sequence_diagnostic.py', 'scripts/run_queue.py',
           'src/data/operators.py', 'src/models/recurrent.py', 'src/train.py',
           'src/runtime.py', 'src/serialization.py', 'src/binding_ablation.py')


def encode_sequence(seq):
    if not isinstance(seq, (list, tuple)) or not 1 <= len(seq) <= 6 or any(type(v) is not int or not 0 <= v < 6 for v in seq):
        raise ValueError('Sequence requires 1..6 opaque relation IDs; 7–12 stay sealed')
    return [*seq, 6, *([7] * (98-len(seq))), 8]


def decode_sequence(tokens):
    if not isinstance(tokens, list) or len(tokens) != 100 or any(type(v) is not int for v in tokens):
        raise ValueError('Expected 100 integer slots')
    try:
        end = tokens.index(6)
        seq = tokens[:end]
        if encode_sequence(seq) != tokens:
            raise ValueError('Noncanonical sequence encoding')
    except ValueError as exc:
        raise ValueError('Noncanonical sequence encoding') from exc
    return seq


def independent_answer(seq, table):
    # Recursive prefix evaluation checks the iterative production fold, including the Latin left-fold order.
    return seq[0] if len(seq) == 1 else table[independent_answer(seq[:-1], table)][seq[-1]]


def build_bank():
    pools = {k: [] for k in ('train', 'selection', 'confirmation', 'pseudo_ood')}
    for k in range(1, 7):
        rows = sorted(itertools.product(range(6), repeat=k), key=lambda s: (
            hashlib.sha256(f'{EXPERIMENT}:566:{",".join(map(str,s))}'.encode()).hexdigest(), s))
        if k <= 2:
            pools['train'].extend(rows)
        elif k <= 4:
            n = 144 if k == 3 else 864
            v = 36 if k == 3 else 216
            for name, subset in (('train',rows[:n]),('selection',rows[n:n+v]),('confirmation',rows[n+v:])):
                pools[name].extend(subset)
        else:
            pools['pseudo_ood'].extend(rows[:100])
    pools = {k: [list(s) for s in rows] for k,rows in pools.items()}
    targets = {}
    for pool, rows in pools.items():
        targets[pool] = {}
        for condition in CONDITIONS:
            table = TABLES[condition]
            answers = [fold(seq, table) for seq in rows]
            if answers != [independent_answer(seq, table) for seq in rows]:
                raise ValueError('Independent left-fold gold mismatch')
            targets[pool][condition] = answers
    return dict(experiment=EXPERIMENT, seed=566, sequences=pools, targets=targets,
                tables={k: table_hash(TABLES[k]) for k in CONDITIONS})


def validate_bank(bank):
    # The finite frozen domains are small enough to check exact membership, order and golds without trusting a manifest.
    if bank != build_bank():
        raise ValueError('Frozen sequence bank/split/label/table mismatch')


def inputs(bank, condition, indices):
    if condition not in CONDITIONS:
        raise ValueError('Only the paired core operators are active')
    return (torch.tensor([encode_sequence(bank['sequences']['train'][i]) for i in indices],dtype=torch.long),
            torch.tensor([bank['targets']['train'][condition][i] for i in indices],dtype=torch.long))


def training_inputs(bank, condition, smoke_limit=None):
    rows = bank['sequences']['train']
    groups = [[i for i,s in enumerate(rows) if len(s)==k] for k in range(1,5)]
    if smoke_limit is not None:
        # Training-only fixture: interleave unique strings; never consume scarce held-out finite-domain cases.
        indices = [i for batch in itertools.zip_longest(*groups) for i in batch if i is not None][:smoke_limit]
    else:
        indices = [i for group in groups for i in group*(864//len(group))]
    return inputs(bank, condition, indices)


def overfit_inputs(bank, condition, smoke_limit=None):
    rows = bank['sequences']['train']
    indices = [i for k,n in ((1,6),(2,18),(3,20),(4,20)) for i in [j for j,s in enumerate(rows) if len(s)==k][:n]]
    if smoke_limit is not None:
        indices = indices[:min(64,smoke_limit)]
    return inputs(bank,condition,indices)


def validate_config(config, member):
    c = copy.deepcopy(config); d,t = c['data'],c['training']; smoke=c['stage']=='smoke'
    if any(type(k) is not int or not 1<=k<=6 for field in ('train_depths','validation_depths') for k in d[field]):
        raise ValueError('Depths7–12 stay sealed')
    if c['conditions'] != list(CONDITIONS) or c['seed']!=566 or t['dtype']!='float32' or t['max_steps']!=8:
        raise ValueError('Frozen paired operators, seed566 and FP32 cap8 required')
    if any(d.get(k)!=v for k,v in dict(nodes=24,edges=32,classes=6,sequence_length=100).items()):
        raise ValueError('Keep loader contract; graph fields are unused auxiliary metadata')
    if c['evaluation'] != dict(caps=[8,16],select_on='id_validation_only'):
        raise ValueError('Frozen evaluation caps/selection policy required')
    if smoke:
        require_smoke_limits(c)
        q = c.setdefault('sequence',dict(phase='smoke'))
        if q != {'phase':'smoke'}:
            raise ValueError('Smoke cannot activate real phases or evidence')
        t['device']='cpu'
        d.update(train_depths=[1,2,3,4],validation_depths=[3,4,5,6])
    else:
        q=c['sequence']
        if (c['stage']!='sequence_diagnostic' or q.get('phase') not in ('preflight','prepare')
                or set(q) != ({'phase'} if q.get('phase')=='preflight' else {'phase','preflight_run','smoke_run'})
                or d != dict(nodes=24,edges=32,classes=6,sequence_length=100,train_depths=[1,2,3,4],validation_depths=[3,4,5,6],train_examples=1050,validation_examples=452)
                or c['model']!=dict(width=128,attention_heads=4,ffn_width=512,shared_layers_per_loop=1,input_injection=True,recurrence_index_embedding=False,dropout=0.)
                or t != dict(device='mps',dtype='float32',batch_size=32,optimizer='adamw',learning_rate=.0003,weight_decay=.01,gradient_clip_norm=1.,max_steps=8,steps=0,cpu_threads=1)):
            raise ValueError('Frozen sequence preparation required; pilot inactive')
        if member!=LEAD:
            raise PermissionError('Real preparation belongs to Sohail')
        if q['phase']=='prepare':
            require_training_machine(member)
    if t['batch_size']>d['train_examples']:
        raise ValueError('Need at least a full training batch')
    return c


def verify_evidence(root, run_id, phase):
    folder = _folder(root,run_id,phase)
    r=json.loads((folder/'run.json').read_text());m=json.loads((folder/'metrics.json').read_text());c=load_config(folder/'config.yaml')
    if (r['status']!='ok' or m.get('experiment')!=EXPERIMENT or m.get('phase')!=phase or m.get('gate_passed') is not True
            or m.get('heldout_predictions')!=0 or r['config_hash']!=digest(c)
            or r['source_hash']!=digest(r['source_files'])
            or any(r['source_files'].get(k)!=v for k,v in source_hashes(SOURCES).items())):
        raise ValueError('Missing, failed or stale sequence evidence')
    for name,value in r['source_files'].items():
        if file_hash(folder/'source'/name)!=value:
            raise ValueError('Source archive changed')
    if file_hash(folder/'bank.pt')!=m['bank_sha256'] or file_hash(folder/'manifest.jsonl')!=m['manifest_sha256']:
        raise ValueError('Frozen bank/manifest changed')
    bank=torch.load(folder/'bank.pt',map_location='cpu',weights_only=True);validate_bank(bank)
    if (folder/'manifest.jsonl').read_text()!=manifest(bank):
        raise ValueError('Manifest does not match frozen inputs')
    if phase=='preflight':
        if c['stage']!='sequence_diagnostic' or m.get('model_executions')!=0 or m.get('optimizer_steps')!=0:
            raise ValueError('Preflight must be data-only')
    elif phase=='smoke':
        if c['stage']!='smoke' or r['device']!='cpu' or set(m.get('conditions',{}))!=set(CONDITIONS):
            raise ValueError('Both-operator CPU smoke required')
        validate_config(c,LEAD)
        initial=[]
        for condition in CONDITIONS:
            for current,suffix in (('overfit','overfit'),('calibrate','calibration')):
                row=m['conditions'][condition][current];initial.append(row['initial_parameter_hash'])
                path=folder/f'checkpoints/{condition}-{suffix}.pt'
                resolved=load_config(folder/f'{condition}-{current}-config.yaml')
                if file_hash(path)!=row['checkpoint_id'] or digest(resolved)!=row['resolved_config_hash']:
                    raise ValueError('Smoke checkpoint/config changed')
                cp=torch.load(path,map_location='cpu',weights_only=True)
                if cp['source_hash']!=r['source_hash'] or cp['bank_sha256']!=m['bank_sha256'] or cp['config_hash']!=digest(resolved) or not all(torch.isfinite(v).all() for v in cp['model'].values()):
                    raise ValueError('Smoke checkpoint identity/nonfinite weights')
            row=m['conditions'][condition]['overfit'];path=folder/f'traces/{condition}-overfit.pt'
            if file_hash(path)!=row['measurement']['trace_sha256'] or file_hash(folder/f'traces/{condition}-history.pt')!=row['history_sha256']:
                raise ValueError('Smoke traces changed')
            trace=torch.load(path,map_location='cpu',weights_only=True)
            x,y=overfit_inputs(bank,condition,c['data']['train_examples'])
            if (not torch.equal(trace['tokens'],x) or not torch.equal(trace['targets'],y) or trace['checkpoint_id']!=row['checkpoint_id']
                    or trace['logits'].shape!=(len(x),4,6) or trace['raw_halt_logits'].shape!=(len(x),4)
                    or not all(torch.isfinite(trace[k]).all() for k in ('logits','raw_halt_logits'))):
                raise ValueError('Smoke trace inputs/shape/identity mismatch')
            correct=(trace['logits'].argmax(-1)==y[:,None]).sum(0).tolist()
            if correct!=row['measurement']['correct_by_loop'] or row['train_accuracy']!=correct[-1]/len(x):
                raise ValueError('Smoke metric mismatch')
            timing=m['conditions'][condition]['calibrate'];times=timing['step_seconds']
            if len(times)!=c['training']['steps'] or timing['measured_steps']!=len(times) or timing['warmup_steps']!=1 or not all(0<v<float('inf') for v in times) or timing['seconds_per_step']!=sum(times)/len(times):
                raise ValueError('Incomplete smoke calibration')
        if len(set(initial))!=1:
            raise ValueError('Smoke fresh initialization mismatch')
    else:
        raise ValueError('Only preflight/smoke prerequisites supported')
    return bank,m,c


def manifest(bank):
    return ''.join(json.dumps(dict(pool=pool,sequence=seq,length=len(seq),group=digest(seq),
        targets={k:bank['targets'][pool][k][i] for k in CONDITIONS}),sort_keys=True)+'\n'
        for pool,rows in bank['sequences'].items() for i,seq in enumerate(rows))


def preparation_inputs(config, root):
    verify_evidence(root,config['sequence']['smoke_run'],'smoke')
    bank,_,prior=verify_evidence(root,config['sequence']['preflight_run'],'preflight')
    if any(config[k]!=prior[k] for k in ('data','model','training','seed','conditions')):
        raise ValueError('Preparation differs from frozen preflight')
    return bank


def save_checkpoint(model, config, condition, suffix, run):
    path=run.path/f'checkpoints/{condition}-{suffix}.pt'
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise FloatingPointError('Nonfinite checkpoint')
    torch.save(dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        condition=condition,config_hash=digest(config),source_hash=run.record['source_hash'],bank_sha256=run.metrics['bank_sha256']),path)
    return file_hash(path)


def fit_tiny(model, bank, config, condition, run, result):
    t=config['training'];device=next(model.parameters()).device
    x,y=overfit_inputs(bank,condition,config['data']['train_examples'] if config['stage']=='smoke' else None)
    def progress(check):
        result.setdefault('progress',[]).append(check);run.save()
    trained=train_steps(model,x.to(device),y.to(device),t['steps'],t['batch_size'],t['learning_rate'],
        cap=8,fixed_horizon=4,seed=config['seed'],weight_decay=t['weight_decay'],gradient_clip_norm=t['gradient_clip_norm'],check_every=t['check_every'],callback=progress)
    cp=save_checkpoint(model,config,condition,'overfit',run)
    history=run.path/f'traces/{condition}-history.pt'
    torch.save({k:v for k,v in trained.items() if k!='optimizer'},history)
    model.eval();measured=measure(model,(x,y),4,t['batch_size'],run.path/f'traces/{condition}-overfit.pt',cp)
    return dict(steps=trained['steps'],examples=len(x),unique_examples=len(torch.unique(x,dim=0)),horizon=4,
        length_counts=dict(Counter((x==6).nonzero()[:,1].tolist())),train_accuracy=measured['accuracy_by_loop'][-1],
        checkpoint_id=cp,measurement=measured,history_sha256=file_hash(history))


def run_sequence(config, run, member):
    c=validate_config(config,member);phase=c['sequence']['phase'];smoke=c['stage']=='smoke'
    run.config=c;run.record.update(config_hash=digest(c),stage=c['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    run.metrics.update(experiment=EXPERIMENT,phase=phase,stage='auxiliary_pilot',split='training_only',heldout_predictions=0,
        preparation_gate_passed=False,task='ordered relation sequence; no graph',length_visible=True,
        graph_learning_gate_cleared=False,lookup_lengths=[1,2],selection_lengths=[3,4])
    bank=preparation_inputs(c,run.root) if phase=='prepare' else build_bank()
    torch.save(bank,run.path/'bank.pt');(run.path/'manifest.jsonl').write_text(manifest(bank))
    run.metrics.update(bank_sha256=file_hash(run.path/'bank.pt'),bank_identity=digest(bank),manifest_sha256=file_hash(run.path/'manifest.jsonl'),tables=bank['tables'],
        unique_counts={k:len(v) for k,v in bank['sequences'].items()},length_counts={k:dict(Counter(map(len,v))) for k,v in bank['sequences'].items()})
    if phase=='preflight':
        run.record.update(device='cpu',dtype='int64',interpretation='Frozen sequence-only paired splits and independent targets; no model execution.')
        run.metrics.update(gate_passed=True,model_executions=0,optimizer_steps=0);return run.metrics
    device=select_device(c['training']['device']);run.record.update(device=str(device),dtype='float32',model_class='RecurrentTransformer')
    for name in ('checkpoints','traces'):(run.path/name).mkdir()
    run.metrics['conditions']={k:{} for k in CONDITIONS};initial=[]
    for current in ('overfit','calibrate'):
        for condition in CONDITIONS:
            model=build_model(c,device)
            row=run.metrics['conditions'][condition][current]=dict(initial_parameter_hash=_parameter_hash(model),unique_parameters=sum(p.numel() for p in model.parameters()))
            initial.append(row['initial_parameter_hash']);print(f'sequence {condition} {current}',flush=True)
            resolved=copy.deepcopy(c)
            resolved['training'].update(steps=c['training']['steps'] if smoke else (1500 if current=='overfit' else 500),
                check_every=min(8,c['training']['steps']) if smoke else 50,learning_rate=.003 if current=='overfit' else .0003,
                fixed_horizon=4 if current=='overfit' else 8)
            if current=='calibrate':resolved['training']['warmup_steps']=1 if smoke else 20
            (run.path/f'{condition}-{current}-config.yaml').write_text(yaml.safe_dump(resolved,sort_keys=False));row['resolved_config_hash']=digest(resolved)
            if current=='overfit':
                row.update(fit_tiny(model,bank,resolved,condition,run,row));run.save()
                if not smoke and row['train_accuracy']!=1.:
                    raise RuntimeError(f'{condition} sequence overfit failed; all calibration blocked')
            else:
                x,y=training_inputs(bank,condition,c['data']['train_examples'] if smoke else None)
                calibrate_arm(model,(x,y),resolved,'fixed',run,row)
                row.update(updates=row['warmup_steps']+row['measured_steps'],presented_examples=len(x),unique_examples=len(torch.unique(x,dim=0)),
                    batch_policy='fixed ordered sequences; balanced lengths in real run; CPU source sampling and device transfer timed')
                row['checkpoint_id']=save_checkpoint(model,resolved,condition,'calibration',run)
            run.save()
    if len(set(initial))!=1 or len({run.metrics['conditions'][k]['calibrate']['index_rng_state_sha256'] for k in CONDITIONS})!=1:
        raise ValueError('Matched initialization/sampling violated')
    run.metrics.update(gate_passed=True,preparation_gate_passed=not smoke,model_executions=4,
        optimizer_steps=sum(row.get('steps',row.get('updates',0)) for phases in run.metrics['conditions'].values() for row in phases.values()))
    run.record['interpretation']='Training-only sequence memorization and fresh timing; neither held-out fold learning nor graph learning established.'
    run.record['follow_ups']='Inspect both overfit gates and 500-step MPS calibration before freezing one pilot budget. No automatic pilot/halting/OOD.'
    return run.metrics
