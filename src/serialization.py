"""Paired presentation diagnostic with a frozen, selection-independent ID bank."""
import copy
import hashlib
import json
import time

import torch
import yaml
from torch.nn import functional as F

from src.binding_ablation import load_bank, source_hashes, _folder, _read, _parameter_hash
from src.data.encode import encode, decode
from src.data.generator import make_dataset, generate, namespace_seed
from src.data.operators import TABLES
from src.data.solver import solve
from src.models.recurrent import RecurrentTransformer
from src.runtime import (digest, seed_all, select_device, synchronize, require_smoke_limits,
                         require_training_machine, load_config)
from src.train import train_steps

EXPERIMENT = 'serialization_v1'
ARMS = ('fixed', 'augmented')
NAMESPACE = 'serialization-acceptance-v2'
SOURCES = ('src/serialization.py', 'src/train.py', 'src/runtime.py', 'src/models/recurrent.py',
           'src/binding_ablation.py', 'src/data/generator.py', 'src/data/encode.py',
           'src/data/solver.py', 'src/data/operators.py', 'scripts/serialization.py', 'scripts/run_queue.py')


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serialize_tokens(tokens, seed, rename=True, reorder=True):
    """Independent per-example permutations; no global or training-schedule RNG use."""
    if tokens.dtype != torch.int64 or tokens.ndim != 2 or tokens.shape[1] != 100 or not len(tokens):
        raise ValueError('Serialization requires nonempty int64 [batch,100] atomic tokens')
    result = tokens.detach().cpu().clone()
    generator = torch.Generator().manual_seed(seed % (2**63))
    for row in result:
        edges = row[:96].view(32, 3)
        if (not bool(((edges[:, [0, 2]] >= 0) & (edges[:, [0, 2]] < 24)).all())
                or not bool(((edges[:, 1] >= 24) & (edges[:, 1] < 30)).all())
                or row[96] != 30 or row[99] != 31
                or not bool(((row[97:99] >= 0) & (row[97:99] < 24)).all())):
            raise ValueError('Malformed atomic slots')
        if rename:
            names = torch.randperm(24, generator=generator)
            edges[:, 0] = names[edges[:, 0]]
            edges[:, 2] = names[edges[:, 2]]
            row[97:99] = names[row[97:99]]
        if reorder:
            row[:96] = edges[torch.randperm(32, generator=generator)].reshape(-1)
    return result.to(tokens.device)


def acceptance_views(tokens, targets, seed):
    views = dict(original=(tokens.clone(), targets.clone()),
                 entity_names=(serialize_tokens(tokens, namespace_seed(seed, 'acceptance-names'), reorder=False), targets.clone()),
                 edge_order=(serialize_tokens(tokens, namespace_seed(seed, 'acceptance-order'), rename=False), targets.clone()))
    edited = tokens.clone()
    edges = edited[:, :96].reshape(-1, 32, 3)
    matches = (edges[:, :, 0] == edited[:, 97, None]) & (edges[:, :, 2] == edited[:, 98, None])
    if not bool((matches.sum(1) == 1).all()):
        raise ValueError('Acceptance requires one direct query edge')
    rows, columns = matches.nonzero(as_tuple=True)
    if not torch.equal(edges[rows, columns, 1]-24, targets):
        raise ValueError('Direct-edge target mismatch')
    edges[rows, columns, 1] = 24+(edges[rows, columns, 1]-24+1) % 6
    views['query_relation'] = edited, (targets+1) % 6
    return views


def tensors(pairs):
    return (torch.tensor([encode(p['parallel']['visible']) for p in pairs], dtype=torch.int64),
            torch.tensor([p['parallel']['target'] for p in pairs], dtype=torch.int64))


def normalize(config):
    config = copy.deepcopy(config)
    if config['stage'] == 'smoke':
        config['conditions'] = ['parallel']
        config['data'].update(train_depths=[1], validation_depths=[1])
        config.setdefault('serialization', dict(phase='smoke', acceptance_examples=8))
        config['training'].setdefault('check_every', min(8, config['training']['steps']))
    return config


def validate_config(config, member):
    config = normalize(config)
    s, d, t = config['serialization'], config['data'], config['training']
    phase = s.get('phase')
    if (phase not in ('smoke', 'preflight', 'overfit', 'calibrate', 'pilot')
            or config['conditions'] != ['parallel'] or d['train_depths'] != [1] or d['validation_depths'] != [1]
            or type(s.get('acceptance_examples')) is not int or s['acceptance_examples'] < 1):
        raise ValueError('Serialization requires depth-one data and a positive acceptance count')
    if config['stage'] == 'smoke':
        require_smoke_limits(config)
        if phase not in ('smoke', 'calibrate') or s['acceptance_examples'] > 16:
            raise ValueError('Smoke phase/count cannot bypass real gates')
    else:
        if config['stage'] != 'serialization' or phase == 'smoke':
            raise ValueError('Real diagnostic stage mismatch')
        if phase != 'preflight':
            require_training_machine(member)
        if (config['seed'] != 566 or d['train_examples'] != 1200 or d['validation_examples'] != 400
                or s['acceptance_examples'] != 400 or s.get('acceptance_namespace') != NAMESPACE
                or s.get('source_run') != '20261026-211304-27430798'
                or s.get('source_preflight') != '20261103-152439-b27d762a'):
            raise ValueError('Frozen source/count/namespace mismatch')
        expected_model = dict(width=128, attention_heads=4, ffn_width=512, shared_layers_per_loop=1,
                              input_injection=True, recurrence_index_embedding=False, dropout=0.)
        if config['model'] != expected_model:
            raise ValueError('Frozen original model mismatch')
        expected = dict(device='mps', dtype='float32', batch_size=32, optimizer='adamw',
                        learning_rate=.003 if phase == 'overfit' else .0003, weight_decay=.01,
                        gradient_clip_norm=1., max_steps=8, cpu_threads=1)
        if any(t.get(k) != v for k, v in expected.items()):
            raise ValueError('Frozen training settings mismatch')
        if phase == 'overfit' and any(t.get(k) != v for k, v in dict(steps=1500, check_every=50, fixed_horizon=4).items()):
            raise ValueError('Overfit requires 64 fixed presentations, horizon4, bounded1500/check50')
        if phase == 'calibrate' and any(t.get(k) != v for k, v in dict(steps=500, warmup_steps=20, fixed_horizon=8).items()):
            raise ValueError('Calibration requires20warmups/500measured cap8steps')
        if phase == 'pilot' and s.get('budget_frozen') is not True:
            raise ValueError('Pilot budget must be frozen after calibration')
    if phase != 'preflight':
        if type(t.get('steps')) is not int or t['steps'] < 1 or t['max_steps'] != 8:
            raise ValueError('Positive bounded step budget and cap8 required')
        if phase in ('smoke', 'pilot') and (t.get('fixed_horizon') is not None
                or type(t.get('check_every')) is not int or not 1 <= t['check_every'] <= t['steps']):
            raise ValueError('Sampled horizons and fixed checkpoint schedule required')
    return config


def build_bank(config, root):
    s = config['serialization']
    smoke = config['stage'] == 'smoke'
    if smoke:
        train = make_dataset(config['data']['train_examples'], [1], config['seed'], 'train')
        selection = make_dataset(config['data']['validation_examples'], [1], config['seed'], 'validation')
    else:
        bridge = copy.deepcopy(config)
        bridge['ablation'] = dict(source_run=s['source_run'], data_preflight=s['source_preflight'])
        train, selection = load_bank(bridge, root)
    excluded = {p['parallel']['audit']['group_id'] for p in train+selection}
    namespace = f'smoke-{NAMESPACE}' if smoke else NAMESPACE
    # Separate partitions guarantee smoke predictions cannot expose real acceptance families.
    split = 'validation' if smoke else 'id_test'
    acceptance, candidate = [], 0
    while len(acceptance) < s['acceptance_examples']:
        if candidate >= 100*s['acceptance_examples']:
            raise RuntimeError('Could not produce disjoint acceptance families')
        pair = generate(1, namespace_seed(config['seed'], f'{namespace}:{candidate}'), split)
        candidate += 1
        group = pair['parallel']['audit']['group_id']
        if group not in excluded:
            acceptance.append(pair)
            excluded.add(group)
    x, y = tensors(acceptance)
    views = acceptance_views(x, y, namespace_seed(config['seed'], namespace))
    for tx, ty in views.values():
        for row, label in zip(tx.tolist(), ty.tolist()):
            visible = decode(row)
            if any(solve(visible, table)[0] != label for table in TABLES.values()):
                raise ValueError('Acceptance view failed independent label check')
    return dict(train=train, selection=selection, acceptance=acceptance, views=views,
                acceptance_namespace=namespace)


def bank_identity(bank):
    return digest(dict(acceptance_namespace=bank['acceptance_namespace'],
                       manifests={key: [p['parallel']['audit'] for p in bank[key]]
                                 for key in ('train', 'selection', 'acceptance')},
                       views={key: [x.tolist(), y.tolist()] for key, (x, y) in bank['views'].items()}))


def frozen_bank(config, root):
    folder = _folder(root, config['serialization'].get('preflight_run'), 'serialization preflight')
    record, metrics = _read(folder, 'run.json'), _read(folder, 'metrics.json')
    prior = load_config(folder/'config.yaml')
    if (record['status'] != 'ok' or metrics.get('experiment') != EXPERIMENT or metrics.get('phase') != 'preflight'
            or metrics.get('model_executions') != 0 or metrics.get('gate_passed') is not True
            or record.get('config_hash') != digest(prior)
            or any(record.get('source_files', {}).get(k) != v for k, v in source_hashes(SOURCES).items())
            or any(prior[k] != config[k] for k in ('seed', 'data', 'model', 'conditions'))
            or any(prior['serialization'].get(k) != config['serialization'].get(k)
                   for k in ('source_run', 'source_preflight', 'acceptance_examples', 'acceptance_namespace'))
            or file_hash(folder/'bank.pt') != metrics.get('bank_sha256')
            or file_hash(folder/'manifest.jsonl') != metrics.get('manifest_sha256')):
        raise ValueError('Preflight source/config/bank mismatch')
    bank = torch.load(folder/'bank.pt', map_location='cpu', weights_only=True)
    if bank_identity(bank) != metrics.get('bank_identity'):
        raise ValueError('Frozen manifest/view mismatch')
    return bank, metrics['bank_identity']


def check_gate(config, root, name):
    folder = _folder(root, config['serialization'].get('prerequisites', {}).get(name), name)
    record, metrics = _read(folder, 'run.json'), _read(folder, 'metrics.json')
    prior = load_config(folder/'config.yaml')
    if (record['status'] != 'ok' or metrics.get('experiment') != EXPERIMENT or metrics.get('phase') != name
            or metrics.get('gate_passed') is not True or record.get('config_hash') != digest(prior)
            or any(record.get('source_files', {}).get(k) != v for k, v in source_hashes(SOURCES).items())
            or set(metrics.get('arms', {})) != set(ARMS)):
        raise ValueError(f'{name} evidence is missing, failed or stale')
    if name == 'smoke':
        if prior['stage'] != 'smoke':
            raise ValueError('Require bounded CPU smoke')
    else:
        if (record.get('device') != 'mps' or record.get('dtype') != 'float32'
                or prior['stage'] != 'serialization'
                or any(prior[k] != config[k] for k in ('seed', 'model', 'data', 'conditions'))
                or prior['serialization']['preflight_run'] != config['serialization']['preflight_run']):
            raise ValueError(f'{name} config/device mismatch')
        for arm in metrics['arms'].values():
            if name == 'overfit' and (arm.get('train_accuracy') != 1. or arm.get('examples') != 64 or arm.get('horizon') != 4):
                raise ValueError('64-example overfit gate failed')
            if name == 'calibrate' and (arm.get('measured_steps') != 500 or arm.get('warmup_steps') != 20
                    or arm.get('seconds_per_step', 0) <= 0 or arm.get('cap') != 8):
                raise ValueError('Fresh calibration incomplete')
    return metrics


def build_model(config, device):
    seed_all(config['seed'], config['training'].get('cpu_threads', 1))
    m = config['model']
    return RecurrentTransformer(m['width'], m['attention_heads'], m['ffn_width'], m['dropout']).to(device)


def presentation(batch, arm, seed, step):
    return serialize_tokens(batch, namespace_seed(seed, f'training-presentation:{step}')) if arm == 'augmented' else batch


@torch.no_grad()
def measure(model, inputs, cap, batch_size, path, checkpoint_id):
    tokens, targets = inputs
    device = next(model.parameters()).device
    traces = [tuple(t.cpu() for t in model.rollout(batch.to(device), cap)) for batch in tokens.split(batch_size)]
    logits, raw = [torch.cat([pair[i] for pair in traces]) for i in (0, 1)]
    if not bool(torch.isfinite(logits).all() and torch.isfinite(raw).all()):
        raise FloatingPointError('Nonfinite evaluation trace')
    torch.save(dict(tokens=tokens.cpu(), targets=targets.cpu(), logits=logits, raw_halt_logits=raw,
                    checkpoint_id=checkpoint_id), path)
    correct = (logits.argmax(-1) == targets.cpu()[:, None]).sum(0)
    return dict(examples=len(tokens), correct_by_loop=correct.tolist(),
                accuracy_by_loop=(correct.double()/len(tokens)).tolist(),
                cross_entropy_by_loop=[float(F.cross_entropy(logits[:, i], targets.cpu())) for i in range(cap)],
                trace_sha256=file_hash(path))


def calibrate_arm(model, inputs, config, arm, run, result):
    tokens, targets = inputs
    device, t = next(model.parameters()).device, config['training']
    targets = targets.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay'])
    generator = torch.Generator().manual_seed(config['seed'])
    durations = []
    warmup = t.get('warmup_steps', 1)
    model.train()
    for step in range(1, warmup+t['steps']+1):
        synchronize(device)
        start = time.perf_counter()
        indices = torch.randperm(len(tokens), generator=generator)[:t['batch_size']]
        batch = presentation(tokens[indices], arm, config['seed'], step).to(device)
        labels = targets[indices]
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model.rollout(batch, 8)[0][:, -1], labels)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite calibration loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t['gradient_clip_norm'], error_if_nonfinite=True)
        optimizer.step()
        synchronize(device)
        if step > warmup:
            durations.append(time.perf_counter()-start)
        if durations and len(durations) % 50 == 0:
            print(f'{arm} calibration {len(durations)}/{t["steps"]}: {sum(durations)/len(durations):.5f}s/step', flush=True)
    result.update(measured_steps=len(durations), warmup_steps=warmup, cap=8,
                  seconds_per_step=sum(durations)/len(durations), measured_wall_seconds=sum(durations),
                  batch_size=t['batch_size'], batch_policy='fresh sampled source batch; augmentation and transfers timed',
                  timing_excludes='generation, validation and logging', step_seconds=durations,
                  index_rng_state_sha256=hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest())


def train_arm(model, bank, config, arm, run, result):
    t, phase = config['training'], config['serialization']['phase']
    device = next(model.parameters()).device
    x, y = tensors(bank['train'][:64] if phase == 'overfit' else bank['train'])
    if phase == 'overfit':
        x = presentation(x, arm, config['seed'], 0)
    # Keep the source bank on CPU; transfer only the presented minibatch.
    validation = tuple(v.to(device) for v in (tensors(bank['selection']) if phase != 'overfit' else (x, y)))
    best_loss, best_step = float('inf'), None

    def save_checkpoint(role, step):
        torch.save(dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        arm=arm, steps=step, config_hash=digest(config), source_hash=run.record['source_hash'],
                        bank_identity=run.metrics['bank_identity']), run.path/f'checkpoints/{arm}-{role}.pt')

    def callback(check):
        nonlocal best_loss, best_step
        result.setdefault('progress', []).append(check)
        if phase != 'overfit' and check['validation_loss'] < best_loss:
            best_loss, best_step = check['validation_loss'], check['step']
            save_checkpoint('selected', best_step)
        run.save()

    def transform(batch, step):
        return (batch if phase == 'overfit' else presentation(batch, arm, config['seed'], step)).to(device)

    # Targets must be on the same device as the presented batch; source tokens remain on CPU.
    trained = train_steps(model, x.to(device) if phase == 'overfit' else x, y.to(device), t['steps'], t['batch_size'], t['learning_rate'],
                          cap=8, fixed_horizon=t.get('fixed_horizon'), seed=config['seed'],
                          weight_decay=t['weight_decay'], gradient_clip_norm=t['gradient_clip_norm'],
                          check_every=t['check_every'], callback=callback, validation=None if phase == 'overfit' else validation,
                          batch_transform=transform)
    save_checkpoint('final', trained['steps'])
    torch.save({key: value for key, value in trained.items() if key != 'optimizer'}, run.path/f'traces/{arm}-history.pt')
    result.update(steps=trained['steps'], selected_step=best_step, selected_ce=best_loss if best_step is not None else None,
                  training_seconds=trained['training_seconds'],
                  horizon_sequence_sha256=digest(trained['horizon_history']),
                  index_rng_state_sha256=hashlib.sha256(trained['index_rng_state'].numpy().tobytes()).hexdigest())
    if phase == 'overfit':
        model.eval()
        checked = measure(model, (x, y), 4, t['batch_size'], run.path/f'traces/{arm}-overfit.pt',
                          file_hash(run.path/f'checkpoints/{arm}-final.pt'))
        result.update(train_accuracy=checked['accuracy_by_loop'][3], examples=len(x), horizon=4,
                      presentation_policy='fixed cached presentations; mechanical overfit only')
        if len(x) != 64 or result['train_accuracy'] != 1.:
            raise RuntimeError(f'{arm} fixed-presentation overfit failed; stop before calibration')


def run_serialization(config, run, member):
    config = validate_config(config, member)
    run.config = config
    run.record.update(config_hash=digest(config), stage=config['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    phase = config['serialization']['phase']
    run.metrics.update(experiment=EXPERIMENT, phase=phase, stage='pilot', split='ID')
    if phase == 'preflight' or config['stage'] == 'smoke':
        bank = build_bank(config, run.root)
        identity = bank_identity(bank)
    else:
        bank, identity = frozen_bank(config, run.root)
        for name in ['smoke'] + (['overfit'] if phase in ('calibrate', 'pilot') else []) + (['calibrate'] if phase == 'pilot' else []):
            check_gate(config, run.root, name)
    run.metrics['bank_identity'] = identity
    if phase == 'preflight':
        torch.save(bank, run.path/'bank.pt')
        (run.path/'manifest.jsonl').write_text(''.join(json.dumps(dict(pool=key, **p['parallel']['audit']), sort_keys=True)+'\n'
            for key in ('train', 'selection', 'acceptance') for p in bank[key]))
        run.record.update(device='cpu', dtype='float32', interpretation='Frozen ID input banks/views; independent labels verified. No model execution.')
        run.metrics.update(bank_sha256=file_hash(run.path/'bank.pt'), gate_passed=True, model_executions=0,
                           optimizer_steps=0, train_examples=len(bank['train']), selection_examples=len(bank['selection']),
                           acceptance_examples=len(bank['acceptance']), manifest_sha256=file_hash(run.path/'manifest.jsonl'))
        return run.metrics
    device = select_device(config['training']['device'])
    run.record.update(device=str(device), dtype='float32', model_class='RecurrentTransformer')
    for name in ('checkpoints', 'traces'):
        (run.path/name).mkdir(exist_ok=True)
    run.metrics['arms'] = {}
    for arm in ARMS:
        model = build_model(config, device)
        result = run.metrics['arms'][arm] = dict(initial_parameter_hash=_parameter_hash(model),
                                                 unique_parameters=sum(p.numel() for p in model.parameters()))
        if phase == 'calibrate':
            calibrate_arm(model, tensors(bank['train']), config, arm, run, result)
        else:
            train_arm(model, bank, config, arm, run, result)
        run.save()
    a, b = [run.metrics['arms'][arm] for arm in ARMS]
    keys = ('initial_parameter_hash', 'unique_parameters')
    if phase != 'overfit':
        keys += ('index_rng_state_sha256',)
    if phase in ('smoke', 'pilot'):
        keys += ('horizon_sequence_sha256',)
    for key in keys:
        if a[key] != b[key]:
            raise RuntimeError(f'Paired-control mismatch: {key}')
    if phase in ('pilot', 'smoke'):
        run.metrics['acceptance_evaluation_order'] = 'after both selected checkpoints frozen'
        for arm in ARMS:
            result = run.metrics['arms'][arm]
            for role in ('selected', 'final'):
                path = run.path/f'checkpoints/{arm}-{role}.pt'
                payload = torch.load(path, map_location='cpu', weights_only=True)
                model = build_model(config, device)
                model.load_state_dict(payload['model'])
                model.eval()
                checkpoint_id = file_hash(path)
                row = result[role] = dict(step=payload['steps'], checkpoint_id=checkpoint_id)
                for pool in ('train', 'selection'):
                    row[pool] = measure(model, tensors(bank[pool]), 16 if pool == 'selection' else 8,
                                        config['training']['batch_size'], run.path/f'traces/{arm}-{role}-{pool}.pt', checkpoint_id)
                row['acceptance'] = {view: measure(model, inputs, 8, config['training']['batch_size'],
                    run.path/f'traces/{arm}-{role}-acceptance-{view}.pt', checkpoint_id) for view, inputs in bank['views'].items()}
                run.save()
            counts = torch.bincount(tensors(bank['train'])[1], minlength=6)
            label = int(counts.argmax())
            result['constant_baseline'] = dict(training_counts=counts.tolist(), selected_class=label,
                selection_accuracy=float((tensors(bank['selection'])[1] == label).double().mean()))
        run.metrics['retrieval_gate_passed'] = config['stage'] != 'smoke' and all(
            row['examples'] == 400 and row['correct_by_loop'][7] >= 360
            for row in b['selected']['acceptance'].values())
    run.metrics['gate_passed'] = True
    run.record['interpretation'] = ('Infrastructure smoke only; cannot certify retrieval.' if config['stage'] == 'smoke'
        else 'Paired serialization diagnostic; inspect retrieval_gate_passed separately from execution gates.')
    run.record['follow_ups'] = 'Review current phase. No automatic budget extension, halting or OOD. Calibration precedes pilot budgeting.'
    return run.metrics
