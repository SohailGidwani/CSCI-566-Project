"""Matched single-question versus two-question supervision on graph families."""
import copy
import hashlib
import json
import math
import random
import time

import torch
import yaml
from torch.nn import functional as F

from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.data.generator import generate, namespace_seed, group_id, partition, VERSION
from src.data.encode import decode, encode
from src.data.operators import TABLES, table_hash
from src.data.solver import solve
from src.query_swap import make_cases
from src.serialization import serialize_tokens, build_model, measure, file_hash
from src.runtime import (digest, load_config, require_smoke_limits, require_training_machine,
                         select_device, synchronize)

EXPERIMENT = 'multi_query_v1'
NAMESPACE = 'multi-query-v1'
ARMS = ('single', 'multi')
OLD_PREFLIGHT = '20261116-230744-1ea1e7a4'
SOURCES = ('src/multi_query.py', 'src/query_swap.py', 'src/serialization.py',
           'src/binding_ablation.py', 'src/train.py', 'src/runtime.py', 'src/models/recurrent.py',
           'src/data/generator.py', 'src/data/encode.py', 'src/data/solver.py', 'src/data/operators.py',
           'scripts/multi_query.py', 'scripts/run_queue.py')


def validate_config(config, member):
    c = copy.deepcopy(config)
    smoke = c['stage'] == 'smoke'
    if smoke:
        require_smoke_limits(c)
        c['conditions'] = ['parallel']
        c['data'].update(train_depths=[1], validation_depths=[1])
        c.setdefault('multi_query', dict(phase='smoke', acceptance_examples=8))
        c['training'].setdefault('check_every', min(8, c['training']['steps']))
    q, d, t = c['multi_query'], c['data'], c['training']
    phase = q['phase']
    counts = [d['train_examples'], d['validation_examples'], q['acceptance_examples'], t['batch_size']]
    if (any(type(n) is not int or n < 2 or n % 2 for n in counts)
            or t['batch_size'] > d['train_examples'] or c['conditions'] != ['parallel']
            or d['train_depths'] != [1] or d['validation_depths'] != [1] or t['max_steps'] != 8
            or t['dtype'] != 'float32'):
        raise ValueError('Depth-one pairs require positive even query-row counts and batch<=training size')
    if smoke:
        if phase not in ('smoke', 'calibrate') or q['acceptance_examples'] > 16 or set(q) - {'phase', 'acceptance_examples'}:
            raise ValueError('Bounded smoke cannot load real banks, phases or acceptance')
    else:
        if c['stage'] != 'multi_query' or phase not in ('preflight', 'overfit', 'calibrate', 'pilot'):
            raise ValueError('Unknown multi-query stage/phase')
        expected_model = dict(width=128, attention_heads=4, ffn_width=512, shared_layers_per_loop=1,
                              input_injection=True, recurrence_index_embedding=False, dropout=0.)
        if (c['seed'] != 566 or c['model'] != expected_model or counts != [2400, 800, 800, 32]
                or q.get('namespace') != NAMESPACE or q.get('exclude_acceptance_run') != OLD_PREFLIGHT):
            raise ValueError('Frozen multi-query model, namespace or family counts mismatch')
        expected = dict(device='mps', dtype='float32', optimizer='adamw', learning_rate=.003 if phase == 'overfit' else .0003,
                        weight_decay=.01, gradient_clip_norm=1., cpu_threads=1)
        if any(t.get(k) != v for k, v in expected.items()):
            raise ValueError('Frozen optimization/device mismatch')
        if phase == 'overfit' and any(t.get(k) != v for k, v in dict(steps=1500, check_every=50, fixed_horizon=4).items()):
            raise ValueError('Overfit requires horizon4/1500updates/check50')
        if phase == 'calibrate' and any(t.get(k) != v for k, v in dict(steps=500, warmup_steps=20, fixed_horizon=8).items()):
            raise ValueError('Fresh calibration requires20warmups/500cap8updates')
        if phase == 'pilot' and (q.get('budget_frozen') is not True or q.get('budget') != dict(
                steps=t['steps'], check_every=t.get('check_every'), calibration_run=q.get('prerequisites', {}).get('calibrate'))):
            raise ValueError('Pilot budget must be explicitly frozen from fresh calibration')
        if phase != 'preflight':
            require_training_machine(member)
    if phase == 'calibrate' and t.get('fixed_horizon') != 8:
        raise ValueError('Calibration requires fixed cap8, including smoke')
    if phase != 'preflight':
        if type(t.get('steps')) is not int or t['steps'] < 1:
            raise ValueError('Positive update budget required')
        if phase in ('smoke', 'pilot') and (t.get('fixed_horizon') is not None or
                type(t.get('check_every')) is not int or not 1 <= t['check_every'] <= t['steps']):
            raise ValueError('Sampled horizons and bounded checkpoint interval required')
    return c


def build_bank(config, root):
    smoke, q = config['stage'] == 'smoke', config['multi_query']
    namespace = f'smoke-{NAMESPACE}' if smoke else NAMESPACE
    excluded, exclusion_hash = set(), None
    if not smoke:
        folder = _folder(root, q['exclude_acceptance_run'], 'old acceptance preflight')
        record = json.loads((folder/'run.json').read_text())
        metrics = json.loads((folder/'metrics.json').read_text())
        if (record['status'] != 'ok' or metrics.get('phase') != 'preflight' or
                metrics.get('experiment') != 'serialization_v1' or file_hash(folder/'bank.pt') != metrics['bank_sha256']):
            raise ValueError('Cannot verify consumed acceptance exclusions')
        old = torch.load(folder/'bank.pt', map_location='cpu', weights_only=True)
        excluded = {p['parallel']['audit']['group_id'] for p in old['acceptance']}
        exclusion_hash = digest(sorted(excluded))
    bank = dict(namespace=namespace, pools={}, excluded_acceptance_groups=sorted(excluded),
                exclusion_hash=exclusion_hash, generator_version=VERSION,
                table_hashes={name: table_hash(table) for name, table in TABLES.items()})
    used = set(excluded)
    sizes = dict(train=config['data']['train_examples']//2, selection=config['data']['validation_examples']//2,
                 acceptance=q['acceptance_examples']//2)
    for pool, count in sizes.items():
        if not smoke:
            print(f'multi-query preflight: generating {count} {pool} families', flush=True)
        split = 'train' if pool == 'train' else ('id_test' if pool == 'acceptance' and not smoke else 'validation')
        rows, labels, manifest, candidate = [], [], [], 0
        rejected = dict(duplicate_or_excluded_group=0, no_alternate=0)
        while len(rows) < count:
            if candidate >= count*100:
                raise RuntimeError('Could not build disjoint multi-query families')
            seed = namespace_seed(config['seed'], f'{namespace}:{pool}:{candidate}')
            candidate += 1
            example = generate(1, seed, split)['parallel']
            group = example['audit']['group_id']
            if group in used:
                rejected['duplicate_or_excluded_group'] += 1
                continue
            cases, _ = make_cases(torch.tensor([encode(example['visible'])]), torch.tensor([example['target']]), config['seed'])
            if not cases:
                rejected['no_alternate'] += 1
                continue
            case = cases[0]
            rows.append([case['original_tokens'], case['swapped_tokens']])
            labels.append([case['original_target'], case['swapped_target']])
            manifest.append(dict(group_id=group, split=split, generator_seed=seed,
                                 original_example_id=example['audit']['example_id'],
                                 eligible_candidates=case['eligible_candidates']))
            used.add(group)
        rng = torch.Generator().manual_seed(namespace_seed(config['seed'], f'{namespace}:{pool}:anchors') % (2**63))
        anchors = torch.zeros(count, dtype=torch.int64)
        anchors[torch.randperm(count, generator=rng)[:count//2]] = 1
        bank['pools'][pool] = dict(tokens=torch.tensor(rows), targets=torch.tensor(labels), anchors=anchors,
                                   manifest=manifest, candidates=candidate, rejected=rejected)
    validate_bank(bank, config)
    return bank


def validate_bank(bank, config):
    seen = set(bank['excluded_acceptance_groups'])
    for pool, n in [('train', config['data']['train_examples']//2), ('selection', config['data']['validation_examples']//2),
                    ('acceptance', config['multi_query']['acceptance_examples']//2)]:
        data = bank['pools'][pool]
        x, y, anchors = data['tokens'], data['targets'], data['anchors']
        if (x.dtype != torch.int64 or y.dtype != torch.int64 or anchors.dtype != torch.int64
                or x.shape != (n, 2, 100) or y.shape != (n, 2) or anchors.shape != (n,)
                or not bool(((anchors == 0) | (anchors == 1)).all()) or int(anchors.sum()) != n//2
                or len(data['manifest']) != n or not torch.equal(x[:, 0, :96], x[:, 1, :96])
                or not bool((y[:, 0] != y[:, 1]).all())):
            raise ValueError('Malformed paired bank')
        expected_split = 'train' if pool == 'train' else ('id_test' if pool == 'acceptance' and config['stage'] != 'smoke' else 'validation')
        for pair, targets, meta in zip(x.tolist(), y.tolist(), data['manifest']):
            group = group_id(decode(pair[0])['edges'])
            if group in seen or group != meta['group_id'] or meta['split'] != expected_split or partition(group) != expected_split:
                raise ValueError('Repeated family, consumed acceptance or incorrect grouped partition')
            seen.add(group)
            if [i for i, (a, b) in enumerate(zip(*pair)) if a != b] != [97, 98]:
                raise ValueError('Pairs must differ only at both query endpoints')
            for row, label in zip(pair, targets):
                for table in TABLES.values():
                    answer, path = solve(decode(row), table)
                    if answer != label or len(path) != 1:
                        raise ValueError('Independent pair target/path check failed')


def bank_identity(bank):
    return digest({**bank, 'pools': {name: {k: v.tolist() if isinstance(v, torch.Tensor) else v
                   for k, v in data.items()} for name, data in bank['pools'].items()}})


def bank_summary(bank):
    summary = {}
    for pool, data in bank['pools'].items():
        y = data['targets']
        summary[pool] = dict(families=len(y), query_rows=2*len(y), candidates=data['candidates'], rejected=data['rejected'],
            anchor_original=int((data['anchors'] == 0).sum()), anchor_alternate=int(data['anchors'].sum()),
            multi_label_counts=torch.bincount(y.flatten(), minlength=6).tolist(),
            single_label_counts=torch.bincount(y[torch.arange(len(y)), data['anchors']].repeat_interleave(2), minlength=6).tolist(),
            transitions=torch.bincount((y[:, 0]*6+y[:, 1]), minlength=36).reshape(6, 6).tolist())
    return summary


def save_bank(bank, run):
    torch.save(bank, run.path/'bank.pt')
    (run.path/'manifest.jsonl').write_text(''.join(json.dumps(dict(pool=pool, **meta), sort_keys=True)+'\n'
        for pool, data in bank['pools'].items() for meta in data['manifest']))
    run.metrics.update(experiment=EXPERIMENT, phase='preflight', gate_passed=True,
        model_executions=0, optimizer_steps=0, bank_identity=bank_identity(bank), bank_sha256=file_hash(run.path/'bank.pt'),
        manifest_sha256=file_hash(run.path/'manifest.jsonl'), pools=bank_summary(bank), exclusion_hash=bank['exclusion_hash'])


def evidence(config, root, run_id, phase):
    folder = _folder(root, run_id, phase)
    record = json.loads((folder/'run.json').read_text())
    metrics = json.loads((folder/'metrics.json').read_text())
    prior = load_config(folder/'config.yaml')
    if (record['status'] != 'ok' or metrics.get('experiment') != EXPERIMENT or metrics.get('phase') != phase
            or metrics.get('gate_passed') is not True or record['config_hash'] != digest(prior)
            or record['source_hash'] != digest(record['source_files'])
            or any(record['source_files'].get(k) != v for k, v in source_hashes(SOURCES).items())):
        raise ValueError(f'{phase} evidence missing, failed or stale')
    for name, value in record['source_files'].items():
        if file_hash(folder/'source'/name) != value:
            raise ValueError('Archived source snapshot mismatch')
    if phase == 'smoke':
        if prior['stage'] != 'smoke': raise ValueError('Need bounded smoke evidence')
    else:
        if (prior['stage'] != 'multi_query' or any(prior[k] != config[k] for k in ('seed', 'model', 'data', 'conditions'))
                or any(prior['multi_query'].get(k) != config['multi_query'].get(k)
                       for k in ('namespace', 'exclude_acceptance_run', 'acceptance_examples'))):
            raise ValueError('Evidence model, data or namespace mismatch')
    return folder, record, metrics, prior


def frozen_bank(config, root):
    folder, _, metrics, _ = evidence(config, root, config['multi_query'].get('preflight_run'), 'preflight')
    if (metrics.get('model_executions') != 0 or metrics.get('optimizer_steps') != 0
            or file_hash(folder/'bank.pt') != metrics['bank_sha256']
            or file_hash(folder/'manifest.jsonl') != metrics['manifest_sha256']):
        raise ValueError('Preflight bank or manifest mismatch')
    bank = torch.load(folder/'bank.pt', map_location='cpu', weights_only=True)
    if bank_identity(bank) != metrics['bank_identity']: raise ValueError('Frozen bank identity mismatch')
    validate_bank(bank, config)
    return bank


def check_gates(config, root):
    q, phase = config['multi_query'], config['multi_query']['phase']
    names = ['smoke'] + (['overfit'] if phase in ('calibrate', 'pilot') else []) + (['calibrate'] if phase == 'pilot' else [])
    for name in names:
        folder, record, metrics, prior = evidence(config, root, q.get('prerequisites', {}).get(name), name)
        if set(metrics.get('arms', {})) != set(ARMS): raise ValueError('Both arms required')
        if name != 'smoke' and (record['device'] != 'mps' or record['dtype'] != 'float32'
                or prior['multi_query'].get('preflight_run') != q['preflight_run']):
            raise ValueError('Real evidence device or bank mismatch')
        for arm, data in metrics['arms'].items():
            if name == 'overfit':
                if (data.get('train_accuracy') != 1. or data.get('presented_examples') != 64 or data.get('horizon') != 4
                        or file_hash(folder/f'checkpoints/{arm}-final.pt') != data['checkpoint_id']
                        or file_hash(folder/f'traces/{arm}-overfit.pt') != data['trace_sha256']):
                    raise ValueError('Paired overfit evidence failed')
            if name == 'calibrate':
                durations = data.get('step_seconds', [])
                if (data.get('measured_steps') != 500 or data.get('warmup_steps') != 20 or data.get('cap') != 8
                        or data.get('updates') != 520 or data.get('presented_rows') != 520*32
                        or len(durations) != 500 or any(not math.isfinite(v) or v <= 0 for v in durations)
                        or not math.isclose(data.get('seconds_per_step', 0), sum(durations)/500, rel_tol=1e-12)
                        or file_hash(folder/f'traces/{arm}-history.pt') != data.get('history_sha256')):
                    raise ValueError('Fresh calibration timing/history evidence failed')
                history = torch.load(folder/f'traces/{arm}-history.pt', map_location='cpu', weights_only=True)
                if len(history) != 520 or any(row['step'] != i+1 or row['horizon'] != 8
                        or len(row['family_indices']) != 16 or len(set(row['family_indices'])) != 16
                        or any(type(j) is not int or not 0 <= j < config['data']['train_examples']//2 for j in row['family_indices'])
                        or not math.isfinite(row['loss']) for i, row in enumerate(history)):
                    raise ValueError('Calibration must record520 cap8 updates on16 families each')
                schedule = [{k: row[k] for k in ('step', 'family_indices', 'horizon')} for row in history]
                if digest(schedule) != data.get('schedule_hash'):
                    raise ValueError('Calibration schedule does not match saved history')
        if name == 'calibrate' and any(metrics['arms']['single'][k] != metrics['arms']['multi'][k]
                for k in ('initial_parameter_hash', 'unique_parameters', 'schedule_hash')):
            raise ValueError('Calibration arms are not matched')


def paired_batch(data, indices, arm, seed, step, fresh):
    if arm not in ARMS: raise ValueError('Unknown arm')
    x, y = data['tokens'][indices].clone(), data['targets'][indices].clone()
    if arm == 'single':
        anchors = data['anchors'][indices]
        x = x[torch.arange(len(x)), anchors][:, None].repeat(1, 2, 1)
        y = y[torch.arange(len(y)), anchors][:, None].repeat(1, 2)
    if fresh:
        presentation_seed = namespace_seed(seed, f'multi-query-presentation:{step}')
        # Reset the local transform RNG for each column: identical permutations within every family.
        x = torch.stack([serialize_tokens(x[:, j], presentation_seed) for j in (0, 1)], dim=1)
    if not torch.equal(x[:, 0, :96], x[:, 1, :96]): raise ValueError('Paired graph presentations differ')
    return x.reshape(-1, 100), y.flatten()


def pair_summary(logits, targets, cap):
    if (targets.ndim != 2 or targets.shape[1] != 2 or len(targets) == 0
            or not bool((targets[:, 0] != targets[:, 1]).all())
            or logits.shape[0] != targets.numel() or not 1 <= cap <= logits.shape[1]):
        raise ValueError('Need aligned different-answer pairs and valid cap')
    pred = logits[:, cap-1].argmax(-1).reshape_as(targets)
    correct = pred == targets
    return dict(families=len(targets), examples=targets.numel(), correct=int(correct.sum()),
                accuracy=float(correct.double().mean()), both_correct=int(correct.all(1).sum()),
                both_correct_rate=float(correct.all(1).double().mean()),
                unchanged_predictions=int((pred[:, 0] == pred[:, 1]).sum()))


def measure_pairs(model, data, cap, batch_size, path, checkpoint_id):
    summary = measure(model, (data['tokens'].reshape(-1, 100), data['targets'].flatten()), cap, batch_size, path, checkpoint_id)
    trace = torch.load(path, map_location='cpu', weights_only=True)
    summary.update(pair_summary(trace['logits'], data['targets'], 8))
    if cap == 16: summary['cap16'] = pair_summary(trace['logits'], data['targets'], 16)
    return summary


def fit_arm(model, bank, config, arm, run):
    t, phase = config['training'], config['multi_query']['phase']
    device = next(model.parameters()).device
    data = bank['pools']['train']
    if phase == 'overfit':
        data = {k: v[:32] if isinstance(v, (torch.Tensor, list)) else v for k, v in data.items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=t['learning_rate'], weight_decay=t['weight_decay'])
    rng, horizons = torch.Generator().manual_seed(config['seed']), random.Random(config['seed'])
    result = run.metrics['arms'][arm]
    history, durations, best, best_step = [], [], float('inf'), None
    warmups = t.get('warmup_steps', 1) if phase == 'calibrate' else 0
    start_training = time.perf_counter()

    def save(role, step):
        torch.save(dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, arm=arm, steps=step,
            config_hash=digest(config), source_hash=run.record['source_hash'], bank_identity=run.metrics['bank_identity']),
            run.path/f'checkpoints/{arm}-{role}.pt')

    for step in range(1, warmups+t['steps']+1):
        synchronize(device)
        start = time.perf_counter()
        indices = torch.randperm(len(data['tokens']), generator=rng)[:t['batch_size']//2]
        horizon = t.get('fixed_horizon') or horizons.randint(1, 8)
        x, y = paired_batch(data, indices, arm, config['seed'], step, fresh=phase != 'overfit')
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model.rollout(x.to(device), horizon)[0][:, -1], y.to(device))
        if not bool(torch.isfinite(loss)): raise FloatingPointError('Nonfinite paired answer loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t['gradient_clip_norm'], error_if_nonfinite=True)
        optimizer.step()
        synchronize(device)
        elapsed = time.perf_counter()-start
        history.append(dict(step=step, family_indices=indices.tolist(), horizon=horizon, loss=float(loss.detach())))
        if phase == 'calibrate':
            if step > warmups: durations.append(elapsed)
            if durations and len(durations) % 50 == 0:
                print(f'{arm} calibration {len(durations)}/{t["steps"]}: {sum(durations)/len(durations):.5f}s/step', flush=True)
            continue
        if step % t['check_every'] == 0 or step == t['steps']:
            model.eval()
            if phase == 'overfit':
                vx, vy = paired_batch(data, torch.arange(len(data['tokens'])), arm, config['seed'], 0, fresh=False)
            else:
                vd = bank['pools']['selection']
                vx, vy = vd['tokens'].reshape(-1, 100), vd['targets'].flatten()
            with torch.no_grad():
                logits = torch.cat([model.rollout(b.to(device), t.get('fixed_horizon') or 8)[0][:, -1].cpu()
                                    for b in vx.split(t['batch_size'])])
                ce, accuracy = float(F.cross_entropy(logits, vy)), float((logits.argmax(-1) == vy).double().mean())
            if not bool(torch.isfinite(logits).all()): raise FloatingPointError('Nonfinite validation logits')
            row = dict(step=step, minibatch_loss=float(loss.detach()), accuracy=accuracy, cross_entropy=ce,
                       pool='presented_training' if phase == 'overfit' else 'selection_all_queries')
            result.setdefault('progress', []).append(row)
            print(f'{arm} step={step} {row["pool"]} accuracy={accuracy:.4f} CE={ce:.5f}', flush=True)
            if phase != 'overfit' and ce < best:
                best, best_step = ce, step
                save('selected', step)
            run.save()
            if phase == 'overfit' and accuracy == 1.: break
    synchronize(device)
    torch.save(history, run.path/f'traces/{arm}-history.pt')
    result.update(updates=len(history), presented_rows=sum(2*len(row['family_indices']) for row in history),
        schedule_hash=digest([{k: row[k] for k in ('step', 'family_indices', 'horizon')} for row in history]),
        history_sha256=file_hash(run.path/f'traces/{arm}-history.pt'), training_seconds=time.perf_counter()-start_training)
    if phase == 'calibrate':
        result.update(measured_steps=len(durations), warmup_steps=warmups, cap=8,
            seconds_per_step=sum(durations)/len(durations), step_seconds=durations,
            timing_scope='family sampling, paired augmentation, transfers, update and MPS synchronization; excludes validation/logging')
        return
    save('final', len(history))
    result.update(selected_step=best_step, selected_ce=None if best_step is None else best)
    if phase == 'overfit':
        model.eval()
        x, y = paired_batch(data, torch.arange(len(data['tokens'])), arm, config['seed'], 0, fresh=False)
        cp = file_hash(run.path/f'checkpoints/{arm}-final.pt')
        checked = measure(model, (x, y), 4, t['batch_size'], run.path/f'traces/{arm}-overfit.pt', cp)
        result.update(train_accuracy=checked['accuracy_by_loop'][3], presented_examples=len(x), families=len(data['tokens']),
                      distinct_queries=32 if arm == 'single' else 64, horizon=4, checkpoint_id=cp, trace_sha256=checked['trace_sha256'])
        if len(x) != 64 or result['train_accuracy'] != 1.: raise RuntimeError('Paired mechanical overfit failed; stop')


def run_multi_query(config, run, member):
    config = validate_config(config, member)
    run.config = config
    run.record.update(config_hash=digest(config), stage=config['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    phase = config['multi_query']['phase']
    run.metrics.update(experiment=EXPERIMENT, phase=phase, stage='pilot', split='ID')
    if phase == 'preflight' or config['stage'] == 'smoke':
        bank = build_bank(config, run.root)
    else:
        bank = frozen_bank(config, run.root)
        check_gates(config, run.root)
    run.metrics.update(bank_identity=bank_identity(bank), pools=bank_summary(bank))
    if phase == 'preflight':
        save_bank(bank, run)
        run.record.update(device='cpu', dtype='float32', interpretation='Input-only paired family checks; zero model execution.')
        return run.metrics
    device = select_device(config['training']['device'])
    run.record.update(device=str(device), dtype='float32', model_class='RecurrentTransformer')
    for name in ('checkpoints', 'traces'): (run.path/name).mkdir(exist_ok=True)
    run.metrics['arms'] = {}
    for arm in ARMS:
        model = build_model(config, device)
        run.metrics['arms'][arm] = dict(initial_parameter_hash=_parameter_hash(model), unique_parameters=sum(p.numel() for p in model.parameters()))
        fit_arm(model, bank, config, arm, run)
        run.save()
    keys = ['initial_parameter_hash', 'unique_parameters'] + ([] if phase == 'overfit' else ['schedule_hash', 'updates', 'presented_rows'])
    if any(run.metrics['arms']['single'][k] != run.metrics['arms']['multi'][k] for k in keys):
        raise RuntimeError('Matched arm initialization/schedule mismatch')
    if phase in ('smoke', 'pilot'):
        run.metrics['acceptance_evaluation_order'] = 'after both selected checkpoints frozen'
        for arm in ARMS:
            result = run.metrics['arms'][arm]
            for role in ('selected', 'final'):
                path = run.path/f'checkpoints/{arm}-{role}.pt'
                payload = torch.load(path, map_location='cpu', weights_only=True)
                model = build_model(config, device)
                model.load_state_dict(payload['model'])
                model.eval()
                cp = file_hash(path)
                row = result[role] = dict(step=payload['steps'], checkpoint_id=cp, acceptance={})
                for pool, cap in [('train', 8), ('selection', 16)]:
                    row[pool] = measure_pairs(model, bank['pools'][pool], cap, config['training']['batch_size'],
                                              run.path/f'traces/{arm}-{role}-{pool}.pt', cp)
                original = bank['pools']['acceptance']
                for view in ('original', 'entity_names', 'edge_order'):
                    data = dict(original)
                    if view != 'original':
                        seed = namespace_seed(config['seed'], f'{bank["namespace"]}:acceptance:{view}')
                        data['tokens'] = torch.stack([serialize_tokens(original['tokens'][:, j], seed,
                            rename=view == 'entity_names', reorder=view == 'edge_order') for j in (0, 1)], dim=1)
                    if not torch.equal(data['tokens'][:, 0, :96], data['tokens'][:, 1, :96]):
                        raise ValueError('Acceptance pair graph mismatch')
                    row['acceptance'][view] = measure_pairs(model, data, 8, config['training']['batch_size'],
                        run.path/f'traces/{arm}-{role}-acceptance-{view}.pt', cp)
                run.save()
            data = bank['pools']['train']
            _, labels = paired_batch(data, torch.arange(len(data['tokens'])), arm, config['seed'], 0, fresh=False)
            counts = torch.bincount(labels, minlength=6)
            cls = int(counts.argmax())
            result['constant_baseline'] = dict(training_counts=counts.tolist(), selected_class=cls,
                selection_accuracy=float((bank['pools']['selection']['targets'] == cls).double().mean()),
                acceptance_accuracy=float((bank['pools']['acceptance']['targets'] == cls).double().mean()))
        run.metrics['retrieval_gate_passed'] = config['stage'] != 'smoke' and all(
            v['families'] == 400 and v['both_correct'] >= 360 for v in run.metrics['arms']['multi']['selected']['acceptance'].values())
    run.metrics['gate_passed'] = True
    run.record['interpretation'] = 'Paired supervision diagnostic; mechanical success is not reliable retrieval or composition.'
    run.record['follow_ups'] = 'Review this phase only; no automatic continuation. Fresh calibration precedes pilot budget. OOD remains sealed.'
    return run.metrics
