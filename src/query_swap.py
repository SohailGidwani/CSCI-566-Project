"""Zero-update query-endpoint intervention on frozen selected checkpoints."""
import copy
import hashlib
import json
import random

import torch
import yaml

from src.data.encode import encode, decode
from src.data.generator import make_dataset, namespace_seed
from src.data.operators import TABLES
from src.data.solver import solve
from src.models.recurrent import RecurrentTransformer
from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.serialization import file_hash
from src.runtime import (ROOT, digest, load_config, require_smoke_limits, require_training_machine,
                         seed_all, select_device)

SOURCE_RUN = '20261116-234225-0c2c9075'
ARMS = ('fixed', 'augmented')
POOLS = ('train', 'selection')
PROTECTED = ('src/models/recurrent.py', 'src/data/encode.py', 'src/data/solver.py',
             'src/data/operators.py', 'src/train.py', 'src/serialization.py', 'src/runtime.py')
PROBE_SOURCES = PROTECTED + ('src/query_swap.py', 'src/data/generator.py', 'src/binding_ablation.py',
                            'scripts/query_swap.py', 'scripts/run_queue.py')
EXPERIMENT = 'query_endpoints_v1'


def make_cases(tokens, targets, seed):
    if tokens.dtype != torch.int64 or targets.dtype != torch.int64 or tokens.ndim != 2 or targets.shape != (len(tokens),):
        raise ValueError('Need aligned int64 atomic tokens and targets')
    cases, transitions = [], [[0]*6 for _ in range(6)]
    for index, (row, label) in enumerate(zip(tokens.tolist(), targets.tolist())):
        visible = decode(row)
        answer, path = solve(visible, TABLES['parallel'])
        if answer != label or len(path) != 1:
            raise ValueError('Original gold/depth-one contract failed')
        candidates = []
        old = visible['query']
        for a, relation, b in visible['edges']:
            if a == old['source'] or b == old['target'] or relation == label:
                continue
            swapped = dict(edges=visible['edges'], query=dict(source=a, target=b))
            try:
                answer, path = solve(swapped, TABLES['parallel'])
            except ValueError:
                continue  # A direct edge can also have a second, longer source-target route.
            if len(path) == 1 and answer == relation:
                candidates.append((a, b, relation))
        if not candidates:
            continue
        example_id = hashlib.sha256(json.dumps(visible, sort_keys=True).encode()).hexdigest()
        rng = random.Random(namespace_seed(seed, f'query-endpoints-v1:{example_id}'))
        a, b, answer = rng.choice(sorted(candidates))
        swapped = dict(edges=visible['edges'], query=dict(source=a, target=b))
        for table in TABLES.values():
            gold, path = solve(swapped, table)
            if gold != answer or len(path) != 1:
                raise ValueError('Independent swap-label verification failed')
        encoded = encode(swapped)
        if [i for i, (x, y) in enumerate(zip(row, encoded)) if x != y] != [97, 98]:
            raise ValueError('Intervention changed more than the two query endpoints')
        cases.append(dict(source_index=index, example_id=example_id, original_tokens=row,
                          swapped_tokens=encoded, original_target=label, swapped_target=answer,
                          eligible_candidates=len(candidates)))
        transitions[label][answer] += 1
    return cases, dict(total=len(tokens), eligible=len(cases), excluded=len(tokens)-len(cases),
                       target_transitions=transitions)


def summarize(original, swapped, old_targets, new_targets):
    if len(old_targets) == 0 or not bool((old_targets != new_targets).all()):
        raise ValueError('Nonempty changed-target pairs required')
    a, b = original.argmax(-1), swapped.argmax(-1)
    old_correct, new_correct = a == old_targets, b == new_targets
    return dict(examples=len(a), original_correct=int(old_correct.sum()), swapped_correct=int(new_correct.sum()),
                original_accuracy=float(old_correct.double().mean()), swapped_accuracy=float(new_correct.double().mean()),
                both_correct=int((old_correct & new_correct).sum()), unchanged_predictions=int((a == b).sum()),
                prediction_agreement=float((a == b).double().mean()),
                originally_correct_retained_now_wrong=int((old_correct & (a == b)).sum()),
                mean_probability_tv=float((original.softmax(-1)-swapped.softmax(-1)).abs().sum(-1).mean()/2))


def validate_config(config, member):
    config = copy.deepcopy(config)
    if config['stage'] == 'smoke':
        require_smoke_limits(config)
        config['conditions'] = ['parallel']
        config['data'].update(train_depths=[1], validation_depths=[1])
        config.setdefault('query_swap', dict(phase='smoke', cap=8))
        if config['query_swap'] != dict(phase='smoke', cap=8):
            raise ValueError('Generic bounded smoke cannot load real evidence or phases')
    else:
        q = config['query_swap']
        if q.get('phase') not in ('preflight', 'probe') or config['stage'] != 'query_swap':
            raise ValueError('Unknown query-swap stage/phase')
        if q['phase'] == 'probe':
            require_training_machine(member)
        if (q.get('source_run') != SOURCE_RUN or config['seed'] != 566 or q.get('cap') != 8
                or config['conditions'] != ['parallel'] or config['data']['train_depths'] != [1]
                or config['data']['validation_depths'] != [1] or config['data']['train_examples'] != 1200
                or config['data']['validation_examples'] != 400 or config['training']['batch_size'] != 32
                or config['training']['device'] != 'mps' or config['training']['dtype'] != 'float32'
                or config['training']['steps'] != 0):
            raise ValueError('Real probe requires frozen025inputs, cap8, MPS/FP32/batch32 and zero updates')
    return config


def read_source(config, root):
    source = _folder(root, config['query_swap']['source_run'], 'source pilot')
    record = json.loads((source/'run.json').read_text())
    metrics = json.loads((source/'metrics.json').read_text())
    prior = load_config(source/'config.yaml')
    if (record['status'] != 'ok' or metrics.get('experiment') != 'serialization_v1'
            or metrics.get('phase') != 'pilot' or record['config_hash'] != digest(prior)
            or record['source_hash'] != digest(record['source_files'])
            or any(prior[k] != config[k] for k in ('seed', 'model', 'data', 'conditions'))):
        raise ValueError('Source pilot/config mismatch')
    for name, value in record['source_files'].items():
        if file_hash(source/'source'/name) != value:
            raise ValueError('Archived source snapshot mismatch')
    for name, value in source_hashes(PROTECTED).items():
        if record['source_files'].get(name) != value:
            raise ValueError(f'Source model/encoding implementation changed: {name}')
    bank = dict(pools={}, checkpoints={}, references={}, source_trace_hashes={})
    for arm in ARMS:
        selected = metrics['arms'][arm]['selected']
        path = source/f'checkpoints/{arm}-selected.pt'
        if file_hash(path) != selected['checkpoint_id']:
            raise ValueError('Selected checkpoint hash mismatch')
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if (payload['arm'] != arm or payload['steps'] != selected['step']
                or payload['config_hash'] != record['config_hash'] or payload['source_hash'] != record['source_hash']
                or payload['bank_identity'] != metrics['bank_identity']):
            raise ValueError('Checkpoint metadata mismatch')
        bank['checkpoints'][arm] = dict(path=str(path.relative_to(root)), sha256=selected['checkpoint_id'], step=selected['step'])
        bank['references'][arm] = {}
        for pool in POOLS:
            trace_path = source/f'traces/{arm}-selected-{pool}.pt'
            expected = selected[pool]['trace_sha256']
            if file_hash(trace_path) != expected:
                raise ValueError('Source input trace hash mismatch')
            trace = torch.load(trace_path, map_location='cpu', weights_only=True)
            if trace['checkpoint_id'] != selected['checkpoint_id'] or not bool(torch.isfinite(trace['logits']).all()):
                raise ValueError('Invalid source trace')
            inputs = dict(tokens=trace['tokens'], targets=trace['targets'])
            if pool in bank['pools'] and any(not torch.equal(v, bank['pools'][pool][k]) for k, v in inputs.items()):
                raise ValueError('Arm source inputs differ')
            bank['pools'][pool] = inputs
            bank['references'][arm][pool] = trace['logits'][:, :8]
            bank['source_trace_hashes'][str(trace_path.relative_to(root))] = expected
    for pool, inputs in bank['pools'].items():
        cases, summary = make_cases(inputs['tokens'], inputs['targets'], config['seed'])
        inputs.update(cases=cases, summary=summary)
    return bank


def case_identity(bank):
    return digest({pool: bank['pools'][pool]['cases'] for pool in POOLS})


def frozen_bank(config, root):
    folder = _folder(root, config['query_swap'].get('preflight_run'), 'query-swap preflight')
    record = json.loads((folder/'run.json').read_text()); metrics = json.loads((folder/'metrics.json').read_text())
    prior = load_config(folder/'config.yaml')
    if (record['status'] != 'ok' or metrics.get('experiment') != EXPERIMENT or metrics.get('phase') != 'preflight'
            or metrics.get('model_executions') != 0 or metrics.get('gate_passed') is not True
            or record['config_hash'] != digest(prior)
            or any(prior[k] != config[k] for k in ('seed','data','model','conditions'))
            or prior['query_swap']['source_run'] != config['query_swap']['source_run']
            or file_hash(folder/'bank.pt') != metrics.get('bank_sha256')
            or file_hash(folder/'manifest.jsonl') != metrics.get('manifest_sha256')
            or any(record['source_files'].get(k) != v for k,v in source_hashes(PROBE_SOURCES).items())):
        raise ValueError('Query-swap preflight source/config/cache mismatch')
    bank = torch.load(folder/'bank.pt', map_location='cpu', weights_only=True)
    if case_identity(bank) != metrics['case_identity']:
        raise ValueError('Frozen query-case identity mismatch')
    for name,h in bank['source_trace_hashes'].items():
        if file_hash(root/name) != h: raise ValueError('Original source trace changed')
    for cp in bank['checkpoints'].values():
        if file_hash(root/cp['path']) != cp['sha256']: raise ValueError('Original checkpoint changed')
    return bank


def check_smoke(config, root):
    folder = _folder(root, config['query_swap'].get('smoke_run'), 'query-swap smoke')
    record=json.loads((folder/'run.json').read_text()); metrics=json.loads((folder/'metrics.json').read_text())
    prior=load_config(folder/'config.yaml')
    if (record['status'] != 'ok' or metrics.get('experiment') != EXPERIMENT or metrics.get('phase') != 'smoke'
            or metrics.get('gate_passed') is not True or metrics.get('optimizer_steps') != 0
            or prior['stage'] != 'smoke' or record['config_hash'] != digest(prior)
            or any(record['source_files'].get(k) != v for k,v in source_hashes(PROBE_SOURCES).items())):
        raise ValueError('Missing or stale query-swap smoke')


def model_from_config(config, device):
    mc=config['model']
    return RecurrentTransformer(mc['width'],mc['attention_heads'],mc['ffn_width'],mc['dropout']).to(device).eval()


@torch.no_grad()
def collect(model, tokens, batch_size, run):
    outputs=[]
    for batch in tokens.split(batch_size):
        run.metrics['model_executions'] += 1
        logits,raw=model.rollout(batch.to(next(model.parameters()).device),8)
        if not bool(torch.isfinite(logits).all() and torch.isfinite(raw).all()):
            raise FloatingPointError('Nonfinite query-swap trace')
        outputs.append((logits.cpu(),raw.cpu()))
    return torch.cat([x[0] for x in outputs]), torch.cat([x[1] for x in outputs])


def smoke_bank(config, run):
    bank=dict(pools={}, checkpoints={}, references={})
    for pool, split, count in [('train','train',config['data']['train_examples']),
                               ('selection','validation',config['data']['validation_examples'])]:
        pairs=make_dataset(count,[1],config['seed'],split)
        x=torch.tensor([encode(p['parallel']['visible']) for p in pairs]); y=torch.tensor([p['parallel']['target'] for p in pairs])
        cases,summary=make_cases(x,y,config['seed'])
        bank['pools'][pool]=dict(tokens=x,targets=y,cases=cases,summary=summary)
    (run.path/'checkpoints').mkdir()
    for arm in ARMS:
        seed_all(config['seed'],1)
        model=model_from_config(config,'cpu')
        path=run.path/f'checkpoints/{arm}-fixture.pt'
        torch.save(dict(model=model.state_dict()),path)
        bank['checkpoints'][arm]=dict(path=str(path.relative_to(run.root)),sha256=file_hash(path),step=0)
        bank['references'][arm]={pool:collect(model,inputs['tokens'],config['training']['batch_size'],run)[0]
                                  for pool,inputs in bank['pools'].items()}
    return bank


@torch.no_grad()
def run_probe(config, bank, run, device):
    (run.path/'traces').mkdir()
    for arm in ARMS:
        cp=bank['checkpoints'][arm]
        payload=torch.load(run.root/cp['path'],map_location='cpu',weights_only=True)
        model=model_from_config(config,device); model.load_state_dict(payload['model'])
        result=run.metrics['arms'][arm]=dict(checkpoint_id=cp['sha256'],selected_step=cp['step'],
                                           weights_before=_parameter_hash(model),pools={})
        for pool,inputs in bank['pools'].items():
            cases=inputs['cases']
            if not cases: raise ValueError(f'No eligible queries in {pool}; no result to interpret')
            original,original_raw=collect(model,inputs['tokens'],config['training']['batch_size'],run)
            reference=bank['references'][arm][pool]
            delta=float((original-reference).abs().max())
            agreement=float((original.argmax(-1)==reference.argmax(-1)).double().mean())
            if delta > .0001 or agreement != 1.:
                raise ValueError(f'Original replay mismatch for {arm}/{pool}: maxdelta={delta}, agreement={agreement}')
            indices=torch.tensor([c['source_index'] for c in cases])
            tx=torch.tensor([c['swapped_tokens'] for c in cases]); old=torch.tensor([c['original_target'] for c in cases]); new=torch.tensor([c['swapped_target'] for c in cases])
            swapped,swapped_raw=collect(model,tx,config['training']['batch_size'],run)
            values=summarize(original[indices,-1],swapped[:,-1],old,new)
            plurality=torch.nn.functional.one_hot(tx[:,1:96:3]-24,6).sum(1).argmax(-1)
            values.update(original_replay_max_logit_difference=delta,original_replay_prediction_agreement=agreement,
                          plurality_original_accuracy=float((plurality==old).double().mean()),
                          plurality_swapped_accuracy=float((plurality==new).double().mean()))
            trace_path=run.path/f'traces/{arm}-{pool}.pt'
            torch.save(dict(checkpoint_id=cp['sha256'],source_indices=indices,original_tokens=inputs['tokens'][indices],
                            swapped_tokens=tx,original_targets=old,swapped_targets=new,original_logits=original[indices],
                            swapped_logits=swapped,original_raw_halt_logits=original_raw[indices],swapped_raw_halt_logits=swapped_raw),trace_path)
            values['trace_sha256']=file_hash(trace_path); result['pools'][pool]=values
            print(f'{arm} {pool}: eligible={len(cases)}/{len(inputs["tokens"])} original={values["original_accuracy"]:.4f} swapped={values["swapped_accuracy"]:.4f} unchanged={values["unchanged_predictions"]}/{len(cases)}',flush=True)
            run.save()
        result.update(weights_after=_parameter_hash(model),original_replay_passed=True)
        if result['weights_before'] != result['weights_after']: raise ValueError('Probe modified weights')


def run_query_swap(config, run, member):
    config=validate_config(config,member)
    run.config=config; run.record.update(config_hash=digest(config),stage=config['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    phase=config['query_swap']['phase']
    run.metrics.update(experiment=EXPERIMENT,phase=phase,stage='pilot',split='ID',optimizer_steps=0,model_executions=0,arms={})
    if phase=='smoke':
        seed_all(config['seed'],1)
        bank=smoke_bank(config,run)
    elif phase=='preflight':
        bank=read_source(config,run.root)
    else:
        check_smoke(config,run.root)
        bank=frozen_bank(config,run.root)
    run.metrics.update(case_identity=case_identity(bank),pools={p:b['summary'] for p,b in bank['pools'].items()})
    if any(not b['cases'] for b in bank['pools'].values()): raise ValueError('No eligible cases in a source pool')
    if phase=='preflight':
        torch.save(bank,run.path/'bank.pt')
        (run.path/'manifest.jsonl').write_text(''.join(json.dumps(dict(pool=p,**case),sort_keys=True)+'\n'
            for p,b in bank['pools'].items() for case in b['cases']))
        run.metrics.update(bank_sha256=file_hash(run.path/'bank.pt'),manifest_sha256=file_hash(run.path/'manifest.jsonl'),gate_passed=True)
        run.record.update(device='cpu',dtype='float32',interpretation='Input-only query eligibility/label checks; frozen cases before inference.')
    else:
        device=select_device('cpu' if phase=='smoke' else config['training']['device'])
        run.record.update(device=str(device),dtype='float32')
        run_probe(config,bank,run,device)
        run.metrics['gate_passed']=True
        run.record['interpretation']=('Untrained bounded CPU fixture only; no scientific result.' if phase=='smoke' else
            'Post-hoc zero-update query-endpoint diagnostic on025selected checkpoints; no acceptance/OOD or exclusive root-cause claim.')
    run.record['follow_ups']='Review query response; do not automatically train, change architecture or unseal OOD.'
    return run.metrics
