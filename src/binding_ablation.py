"""Evidence-gated local binding comparison; original solver behavior is unchanged."""
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from src.binding import binding_cases
from src.data.encode import encode
from src.data.generator import make_dataset
from src.data.operators import TABLES
from src.data.solver import solve
from src.evaluate import forced_metrics_from_trace
from src.models.local_binding import ARMS, LocalBindingTransformer
from src.runtime import (ROOT, digest, load_config, require_smoke_limits,
                         require_training_machine, seed_all, select_device, synchronize)
from src.train import train_steps

EXPERIMENT = 'local_binding_encoder_v1'
DATA_SOURCES = ('src/data/generator.py', 'src/data/operators.py', 'src/data/solver.py', 'src/data/encode.py')
EXPERIMENT_SOURCES = DATA_SOURCES + (
    'src/models/recurrent.py', 'src/models/local_binding.py', 'src/binding_ablation.py',
    'src/train.py', 'src/evaluate.py', 'src/binding.py', 'src/runtime.py',
    'scripts/binding_ablation.py', 'scripts/run_queue.py',
)


def source_hashes(paths):
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}


def normalize_smoke(config):
    """The shared smoke config gets explicit, logged depth-one overrides."""
    config = copy.deepcopy(config)
    if config['stage'] == 'smoke' and 'ablation' not in config:
        config['conditions'] = ['parallel']
        config['data'].update(train_depths=[1], validation_depths=[1])
        config['training']['check_every'] = min(8, config['training']['steps'])
        config['ablation'] = dict(phase='smoke', arms=list(ARMS), probe_examples=8)
    return config


def _folder(root, run_id, purpose):
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in ('.', '..'):
        raise ValueError(f'Missing or unsafe {purpose} run ID')
    folder = Path(root)/'runs'/run_id
    if not (folder/'run.json').is_file():
        raise ValueError(f'Missing {purpose} run: {run_id}')
    return folder


def _read(folder, name):
    return json.loads((folder/name).read_text())


def _sources_match(record, names):
    expected = source_hashes(names)
    if any(record.get('source_files', {}).get(name) != value for name, value in expected.items()):
        raise ValueError('Ablation evidence source implementation mismatch')


def _verify_pairs(train, validation):
    groups = []
    for bank, split in [(train, 'train'), (validation, 'validation')]:
        groups.append(set())
        for pair in bank:
            base = pair['parallel']
            visible = base['visible']
            encode(visible)
            identity = hashlib.sha256(json.dumps(visible, sort_keys=True).encode()).hexdigest()
            groups[-1].add(base['audit']['group_id'])
            for condition, record in pair.items():
                answer, path = solve(visible, TABLES[condition])
                if (record['visible'] != visible or record['target'] != answer or len(path) != 1
                        or record['audit']['answer'] != answer or record['audit']['depth'] != 1
                        or record['audit']['split'] != split or record['audit']['example_id'] != identity
                        or record['audit']['path_edge_ids'] != path):
                    raise ValueError('Depth-one source bank target/input contract failed')
    if groups[0] & groups[1]:
        raise ValueError('Source bank has train/validation family overlap')


def _preflight(config, run):
    source = _folder(run.root, config['ablation'].get('source_run'), 'retrieval source')
    record, metrics = _read(source, 'run.json'), _read(source, 'metrics.json')
    prior = load_config(source/'config.yaml')
    if record['status'] != 'ok' or metrics.get('diagnostic') != 'retrieval':
        raise ValueError('Preflight requires a completed retrieval source')
    if any(prior[key] != config[key] for key in ['seed', 'data', 'conditions']):
        raise ValueError('Preflight source config mismatch')
    _sources_match(record, DATA_SOURCES)
    seed_all(config['seed'], config['training'].get('cpu_threads', 1))
    dc = config['data']
    train = make_dataset(dc['train_examples'], [1], config['seed'], 'train')
    validation = make_dataset(dc['validation_examples'], [1], config['seed'], 'validation')
    manifest = [row['audit'] for pair in train+validation for row in pair.values()]
    original = (source/'manifest.jsonl').read_bytes()
    if manifest != [json.loads(line) for line in original.splitlines()]:
        raise ValueError('Preflight manifest does not exactly replay the source bank')
    _verify_pairs(train, validation)
    torch.save(dict(train=train, validation=validation), run.path/'bank.pt')
    (run.path/'manifest.jsonl').write_bytes(original)
    run.record.update(device='cpu', dtype='float32', data_source_run=source.name)
    run.metrics.update(model_executions=0, optimizer_steps=0, manifest_replay_verified=True,
                       source_run=source.name, source_manifest_sha256=hashlib.sha256(original).hexdigest(),
                       bank_sha256=hashlib.sha256((run.path/'bank.pt').read_bytes()).hexdigest(),
                       train_examples=len(train), validation_examples=len(validation), gate_passed=True)
    run.record['interpretation'] = 'Input-only exact source replay and ignored bank cache; no model execution.'
    print(f'ablation preflight: {len(train)} train/{len(validation)} validation source cases verified', flush=True)


def load_bank(config, root):
    folder = _folder(root, config['ablation'].get('data_preflight'), 'data preflight')
    record, metrics = _read(folder, 'run.json'), _read(folder, 'metrics.json')
    prior = load_config(folder/'config.yaml')
    if (record['status'] != 'ok' or metrics.get('experiment') != EXPERIMENT
            or metrics.get('phase') != 'preflight' or metrics.get('manifest_replay_verified') is not True
            or metrics.get('model_executions') != 0):
        raise ValueError('Invalid data preflight evidence')
    if record.get('config_hash') != digest(prior):
        raise ValueError('Data preflight config hash mismatch')
    if (any(prior[key] != config[key] for key in ['seed', 'data', 'conditions'])
            or prior['ablation']['source_run'] != config['ablation']['source_run']):
        raise ValueError('Data preflight config mismatch')
    _sources_match(record, DATA_SOURCES)
    bank_path = folder/'bank.pt'
    if hashlib.sha256(bank_path.read_bytes()).hexdigest() != metrics['bank_sha256']:
        raise ValueError('Source bank cache hash mismatch')
    source = _folder(root, config['ablation']['source_run'], 'retrieval source')
    manifest = (source/'manifest.jsonl').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != metrics['source_manifest_sha256']:
        raise ValueError('Source manifest changed since preflight')
    bank = torch.load(bank_path, map_location='cpu', weights_only=True)
    train, validation = bank['train'], bank['validation']
    if (len(train), len(validation)) != (config['data']['train_examples'], config['data']['validation_examples']):
        raise ValueError('Source cache size mismatch')
    if [row['audit'] for pair in train+validation for row in pair.values()] != [json.loads(line) for line in manifest.splitlines()]:
        raise ValueError('Cached manifest mismatch')
    _verify_pairs(train, validation)
    return train, validation


def check_evidence(config, root, name):
    folder = _folder(root, config['ablation'].get('prerequisites', {}).get(name), name)
    record, metrics = _read(folder, 'run.json'), _read(folder, 'metrics.json')
    phase = 'calibrate' if name == 'calibration' else name
    if (record['status'] != 'ok' or metrics.get('experiment') != EXPERIMENT or metrics.get('phase') != phase
            or set(metrics.get('arms', {})) != set(ARMS)):
        raise ValueError(f'Invalid ablation {name} phase evidence')
    _sources_match(record, EXPERIMENT_SOURCES)
    prior = load_config(folder/'config.yaml')
    if record.get('config_hash') != digest(prior) or record.get('dtype') != 'float32':
        raise ValueError('Ablation evidence config hash/dtype mismatch')
    if name == 'smoke':
        if prior['stage'] != 'smoke' or metrics.get('gate_passed') is not True:
            raise ValueError('Changed-model smoke gate did not pass')
    else:
        if (prior['stage'] == 'smoke' or record.get('device') != 'mps'
                or any(prior[key] != config[key] for key in ['seed', 'model', 'data', 'conditions'])
                or prior['ablation'].get('data_preflight') != config['ablation'].get('data_preflight')):
            raise ValueError(f'Changed-model {name} config/backend mismatch')
        if name == 'overfit':
            if metrics.get('gate_passed') is not True or any(
                row.get('train_accuracy') != 1. or row.get('examples') != 64 or row.get('horizon') != 4
                for row in metrics['arms'].values()
            ):
                raise ValueError('Changed-model 64-example overfit gate did not pass')
        else:
            if metrics.get('calibration_complete') is not True or any(
                row.get('measured_steps') != 500 or row.get('warmup_steps') != 20
                or row.get('cap') != 8 or row.get('batch_size') != 32
                or row.get('model_class') != 'LocalBindingTransformer' or row.get('seconds_per_step', 0) <= 0
                for row in metrics['arms'].values()
            ):
                raise ValueError('Changed-model 500-step calibration did not complete')
    return metrics


def _validate(config, member):
    ablation, data, training = config['ablation'], config['data'], config['training']
    phase = ablation.get('phase')
    if (phase not in ['preflight', 'smoke', 'overfit', 'calibrate', 'pilot']
            or ablation.get('arms') != list(ARMS) or config['conditions'] != ['parallel']
            or data['train_depths'] != [1] or data['validation_depths'] != [1]):
        raise ValueError('Ablation requires both ordered arms and depth-one parallel data')
    if phase == 'preflight':
        return
    if config['stage'] == 'smoke':
        require_smoke_limits(config)
    else:
        require_training_machine(member)
        if phase == 'smoke':
            raise ValueError('Real ablation phase cannot masquerade as bounded smoke')
        expected_model = dict(width=128, attention_heads=4, ffn_width=512, shared_layers_per_loop=1,
                              input_injection=True, recurrence_index_embedding=False, dropout=0.0)
        if config['stage'] != 'binding_ablation' or config['model'] != expected_model:
            raise ValueError('Real ablation requires the frozen 128/4/512 model')
        expected = dict(device='mps', dtype='float32', batch_size=32, optimizer='adamw',
                        weight_decay=.01, gradient_clip_norm=1., max_steps=8,
                        learning_rate=.003 if phase == 'overfit' else .0003)
        if any(training.get(key) != value for key, value in expected.items()):
            raise ValueError('Real ablation training settings differ from the frozen protocol')
        if phase == 'overfit' and any(training.get(key) != value for key, value in
                                      dict(steps=1500, check_every=50, fixed_horizon=4).items()):
            raise ValueError('Overfit requires fixed horizon4, at most1500 updates/check50')
        if phase == 'calibrate' and any(training.get(key) != value for key, value in
                                        dict(steps=500, warmup_steps=20, fixed_horizon=8).items()):
            raise ValueError('Calibration requires20 warmups/500 measured cap8 steps')
        if phase == 'pilot' and ablation.get('probe_examples') != 64:
            raise ValueError('Real pilot requires the frozen first64 probe cases per split')
    if type(training.get('steps')) is not int or training['steps'] < 1:
        raise ValueError('A measured/calibrated positive step budget is required')
    if phase in ('smoke', 'pilot'):
        if (training.get('fixed_horizon') is not None or type(training.get('check_every')) is not int
                or not 1 <= training['check_every'] <= training['steps'] or training['max_steps'] != 8):
            raise ValueError('Pilot/smoke requires sampled cap8 and a fixed validation-check schedule')
    count = ablation.get('probe_examples', 8)
    if type(count) is not int or not 1 <= count <= 64:
        raise ValueError('Probe case count must be in1..64')


def build_model(config, arm, device):
    seed_all(config['seed'], config['training'].get('cpu_threads', 1))
    model = config['model']
    return LocalBindingTransformer(model['width'], model['attention_heads'], model['ffn_width'],
                                   model['dropout'], arm=arm).to(device)


def _parameter_hash(model):
    return digest({name: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                   for name, value in model.named_parameters()})


def load_model_checkpoint(path, arm, config, expected_hash, source_hash, device):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected_hash:
        raise ValueError('Ablation checkpoint hash mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('arm') != arm or payload.get('model_class') != 'LocalBindingTransformer':
        raise ValueError('Ablation checkpoint arm/model mismatch')
    if digest(payload['config']) != digest(config) or payload['source_hash'] != source_hash:
        raise ValueError('Ablation checkpoint model/config/source mismatch')
    model = build_model(config, arm, device)
    model.load_state_dict(payload['model'])
    return model.eval()


@torch.no_grad()
def _trace(model, pairs, cap, batch_size, path, checkpoint_id):
    tokens = torch.tensor([encode(pair['parallel']['visible']) for pair in pairs], dtype=torch.int64,
                          device=next(model.parameters()).device)
    targets = torch.tensor([pair['parallel']['target'] for pair in pairs], dtype=torch.int64)
    outputs = [tuple(value.cpu() for value in model.rollout(batch, cap)) for batch in tokens.split(batch_size)]
    logits, raw = (torch.cat([row[index] for row in outputs]) for index in [0, 1])
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError('Nonfinite raw halting head')
    depths = torch.ones(len(pairs), dtype=torch.int64)
    torch.save(dict(tokens=tokens.cpu(), targets=targets, logits=logits, raw_halt_logits=raw,
                    depths=depths, checkpoint_id=checkpoint_id,
                    example_ids=[pair['parallel']['audit']['example_id'] for pair in pairs]), path)
    return forced_metrics_from_trace(logits, targets, depths)


@torch.no_grad()
def _probe(model, pairs, count, batch_size, path, checkpoint_id):
    cases = binding_cases(pairs[:min(count, len(pairs))])
    saved, result = dict(checkpoint_id=checkpoint_id, variants={}), {}
    for name, rows in cases.items():
        tokens = torch.tensor([row['tokens'] for row in rows], dtype=torch.int64,
                              device=next(model.parameters()).device)
        targets = torch.tensor([row['target'] for row in rows], dtype=torch.int64)
        outputs = [tuple(value.cpu() for value in model.rollout(batch, 8)) for batch in tokens.split(batch_size)]
        logits, raw = (torch.cat([row[index] for row in outputs]) for index in [0, 1])
        if not bool(torch.isfinite(logits).all() and torch.isfinite(raw).all()):
            raise FloatingPointError('Nonfinite binding probe output')
        prediction, probability = logits[:, -1].argmax(-1), logits[:, -1].softmax(-1)
        if name == 'original':
            original_prediction, original_probability, original_target = prediction, probability, targets
            saved['example_ids'] = [row['example_id'] for row in rows]
        result[name] = dict(examples=len(rows), accuracy=float((prediction == targets).float().mean()),
                            prediction_agreement=float((prediction == original_prediction).float().mean()),
                            mean_probability_tv=float((probability-original_probability).abs().sum(-1).mean()/2),
                            target_change_fraction=float((targets != original_target).float().mean()))
        saved['variants'][name] = dict(tokens=tokens.cpu(), targets=targets, logits=logits, raw_halt_logits=raw)
    torch.save(saved, path)
    return result


def _calibrate(model, tokens, targets, config, run, result):
    cfg = config['training']
    batch, labels = tokens[:cfg['batch_size']], targets[:cfg['batch_size']]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    warmup, repeats, cap = cfg.get('warmup_steps', 1), cfg['steps'], cfg.get('fixed_horizon', 8)
    durations = []
    model.train()
    result.update(measured_steps=0, warmup_steps=warmup, cap=cap, batch_size=len(batch),
                  batch_policy='one repeated preloaded source batch; generation/evaluation excluded')
    for index in range(warmup+repeats):
        synchronize(tokens.device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model.rollout(batch, cap)[0][:, -1], labels)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite calibration loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip_norm'], error_if_nonfinite=True)
        optimizer.step()
        synchronize(tokens.device)
        if index >= warmup:
            durations.append(time.perf_counter()-start)
        if durations and len(durations) % 50 == 0:
            result.update(measured_steps=len(durations), seconds_per_step=float(np.mean(durations)))
            run.save()
            print(f'{model.arm} calibrate {len(durations)}/{repeats}: {np.mean(durations):.5f} seconds/step', flush=True)
    result.update(measured_steps=len(durations), seconds_per_step=float(np.mean(durations)),
                  measured_wall_seconds=float(sum(durations)), step_seconds_p95=float(np.quantile(durations, .95)),
                  examples_per_second=len(batch)/float(np.mean(durations)), peak_accelerator_memory_mb=None)


def _train_arm(model, train, validation, config, run, result, phase):
    cfg, arm = config['training'], model.arm
    device = next(model.parameters()).device
    train = train[:64] if phase == 'overfit' else train
    tokens = torch.tensor([encode(pair['parallel']['visible']) for pair in train], dtype=torch.int64, device=device)
    targets = torch.tensor([pair['parallel']['target'] for pair in train], dtype=torch.int64, device=device)
    val_tokens = torch.tensor([encode(pair['parallel']['visible']) for pair in validation], dtype=torch.int64, device=device)
    val_targets = torch.tensor([pair['parallel']['target'] for pair in validation], dtype=torch.int64, device=device)
    checkpoint = run.path/'checkpoints'/f'{arm}.pt'
    best_loss, best_step = float('inf'), None

    def payload(step):
        return dict(model={key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                    arm=arm, model_class='LocalBindingTransformer', config=config, steps=step,
                    source_hash=run.record['source_hash'], seed=config['seed'])

    def callback(check):
        nonlocal best_loss, best_step
        result.setdefault('progress', []).append(check)
        if phase != 'overfit' and check['validation_loss'] < best_loss:
            best_loss, best_step = check['validation_loss'], check['step']
            torch.save(payload(best_step), checkpoint)
        run.save()

    trained = train_steps(model, tokens, targets, cfg['steps'], cfg['batch_size'], cfg['learning_rate'],
                          cap=cfg['max_steps'], fixed_horizon=cfg.get('fixed_horizon'), seed=config['seed'],
                          weight_decay=cfg['weight_decay'], gradient_clip_norm=cfg['gradient_clip_norm'],
                          check_every=cfg['check_every'], callback=callback,
                          validation=None if phase == 'overfit' else (val_tokens, val_targets))
    final = run.path/'checkpoints'/f'{arm}-last.pt'
    data = payload(trained['steps'])
    data.update(optimizer=trained['optimizer'].state_dict(), index_rng=trained['index_rng_state'],
                horizon_rng=trained['horizon_rng_state'], torch_rng=torch.get_rng_state())
    torch.save(data, final)
    result.update(steps=trained['steps'], training_seconds=trained['training_seconds'],
                  horizon_sequence_sha256=digest(trained['horizon_history']),
                  index_rng_state_sha256=hashlib.sha256(trained['index_rng_state'].numpy().tobytes()).hexdigest())
    model.eval()
    if phase == 'overfit':
        last_id = hashlib.sha256(final.read_bytes()).hexdigest()
        measured = _trace(model, train, cfg['fixed_horizon'], cfg['batch_size'],
                          run.path/'traces'/f'{arm}-overfit.pt', last_id)
        accuracy = measured['accuracy_by_loop'][-1]
        result.update(examples=len(train), horizon=cfg['fixed_horizon'], train_accuracy=accuracy,
                      checkpoint_id=last_id, overfit_gate_passed=accuracy == 1.)
        if len(train) != 64 or accuracy != 1.:
            raise RuntimeError(f'{arm} 64-example overfit gate failed; no later phase authorized')
        return
    result['selection'] = dict(best_step=best_step, best_loss=best_loss, criterion='cap8 ID validation CE; earliest tie')
    for role, path, step in [('selected', checkpoint, best_step), ('final', final, trained['steps'])]:
        checkpoint_id = hashlib.sha256(path.read_bytes()).hexdigest()
        measured_model = load_model_checkpoint(path, arm, config, checkpoint_id, run.record['source_hash'], device)
        roles = result[role] = dict(step=step, checkpoint_id=checkpoint_id)
        for split, pairs, cap in [('training', train, 8), ('validation_id', validation, 16)]:
            suffix = 'validation' if split == 'validation_id' else 'training'
            roles[split] = _trace(measured_model, pairs, cap, cfg['batch_size'],
                                  run.path/'traces'/f'{arm}-{role}-{suffix}.pt', checkpoint_id)
        roles['binding'] = {split: _probe(measured_model, pairs, config['ablation'].get('probe_examples', 8),
                              cfg['batch_size'], run.path/'traces'/f'{arm}-{role}-binding-{split}.pt', checkpoint_id)
                            for split, pairs in [('training', train), ('validation_id', validation)]}
        run.save()
    counts = torch.bincount(targets.cpu(), minlength=6)
    constant = int(counts.argmax())
    result['constant_baseline'] = dict(selection='global training-answer counts; smallest class on ties',
                                      training_counts=counts.tolist(), **{'class': constant},
                                      id_accuracy=float((val_targets.cpu() == constant).float().mean()))
    print(f'{arm}: selected step={best_step} ID8={result["selected"]["validation_id"]["accuracy_by_loop"][7]:.4f}', flush=True)


def run_binding_ablation(config, run, member):
    resolved = normalize_smoke(config)
    _validate(resolved, member)
    if resolved != config:
        run.record['smoke_overrides'] = 'depth-one parallel input bank; resolved config saved'
    config = resolved
    run.config = config
    run.record.update(config_hash=digest(config), stage=config['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    phase = config['ablation']['phase']
    run.metrics.update(experiment=EXPERIMENT, phase=phase, stage='pilot', split='ID')
    if phase == 'preflight':
        _preflight(config, run)
        return run.metrics
    if config['stage'] == 'smoke':
        seed_all(config['seed'], config['training'].get('cpu_threads', 1))
        train = make_dataset(config['data']['train_examples'], [1], config['seed'], 'train')
        validation = make_dataset(config['data']['validation_examples'], [1], config['seed'], 'validation')
        _verify_pairs(train, validation)
    else:
        train, validation = load_bank(config, run.root)
        for name in ['smoke'] + (['overfit'] if phase in ['calibrate', 'pilot'] else []) + (['calibration'] if phase == 'pilot' else []):
            check_evidence(config, run.root, name)
    device = select_device(config['training']['device'])
    run.record.update(device=str(device), dtype='float32', model_class='LocalBindingTransformer')
    run.metrics.update(arms={}, label_view='parallel; all depth-one operator answers coincide',
                       data_preflight=config['ablation'].get('data_preflight'),
                       source_run=config['ablation'].get('source_run'))
    for folder in ['checkpoints', 'traces']:
        (run.path/folder).mkdir(exist_ok=True)
    for arm in ARMS:
        model = build_model(config, arm, device)
        result = run.metrics['arms'][arm] = dict(model_class=type(model).__name__,
            unique_parameters=sum(p.numel() for p in model.parameters()), initial_parameter_hash=_parameter_hash(model))
        if phase == 'calibrate':
            tokens = torch.tensor([encode(pair['parallel']['visible']) for pair in train[:config['training']['batch_size']]], dtype=torch.int64, device=device)
            targets = torch.tensor([pair['parallel']['target'] for pair in train[:len(tokens)]], dtype=torch.int64, device=device)
            _calibrate(model, tokens, targets, config, run, result)
        else:
            _train_arm(model, train, validation, config, run, result, phase)
        run.save()
    left, right = (run.metrics['arms'][arm] for arm in ARMS)
    for key in ['initial_parameter_hash', 'unique_parameters'] + (['horizon_sequence_sha256', 'index_rng_state_sha256'] if phase in ['smoke', 'pilot'] else []):
        if left[key] != right[key]:
            raise RuntimeError(f'Paired-arm control mismatch: {key}')
    run.metrics['execution_passed'] = True
    if phase == 'calibrate':
        run.metrics['calibration_complete'] = True
    else:
        run.metrics['gate_passed'] = True
    run.record['interpretation'] = ('Bounded CPU/small-model integration only; not evidence of solver learning.'
                                    if config['stage'] == 'smoke' else
                                    'Matched local binding diagnostic. Calibration/overfit are infrastructure gates, not ID learning results.')
    run.record['follow_ups'] = 'Review this phase before enqueuing the next. Fresh calibration precedes a matched pilot budget; no automatic training/halting/OOD follow-up.'
    return run.metrics
