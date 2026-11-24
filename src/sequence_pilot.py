"""One measured-budget masked sequence pilot; no confirmation or learned stopping."""
import copy
from datetime import datetime
import hashlib
import json
import math
import time
from zoneinfo import ZoneInfo

import torch
from torch.nn import functional as F
import yaml
from src import sequence_diagnostic as sequence
from src import sequence_recovery as recovery
from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.runtime import LEAD, digest, load_config, require_training_machine, select_device
from src.serialization import file_hash, measure
from src.train import train_steps

EXPERIMENT = 'sequence-mask-pilot-v1'
PREPARE = '20261124-121455-5cfff76c'
PREP_PINS = ('c51fd9d64f84b98f2e7ee09dcfab01a12c9b87d8e24aa791511e61e5190b5506',
             '61dcdca50da72074e102d643ce9dd108bd8a49783064a11df3575066044ea783')
SOURCES = tuple(dict.fromkeys((*recovery.SOURCES, 'src/sequence_pilot.py', 'scripts/sequence_pilot.py')))


def resolve_solver_budget(seconds):
    if (set(seconds) != set(sequence.CONDITIONS)
            or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in seconds.values())):
        raise ValueError('Positive finite calibration times for both operators required')
    updates = min(8000, 250*math.floor(1200/(250*sum(seconds.values()))))
    if updates < 2000:
        raise ValueError('Measured solver budget insufficient; stop for compute review')
    return updates


def validate_config(config, member):
    c = copy.deepcopy(config)
    smoke = c['stage'] == 'smoke'
    q = c.setdefault('pilot', {'phase': 'smoke'}) if smoke else c['pilot']
    if ('recovery' in c or 'sequence' in c or (smoke and q != {'phase': 'smoke'})
            or (not smoke and (c['stage'] != 'sequence_pilot' or set(q) != {'phase', 'prepare_run', 'smoke_run'}
                              or q['phase'] != 'pilot' or q['prepare_run'] != PREPARE))):
        raise ValueError('Only bounded paired solver pilot active; smoke cannot bypass real evidence')
    steps = c['training']['steps']
    interval = c['training'].get('check_every', min(8, steps))
    if (type(steps) is not int or type(interval) is not int or not 1 <= interval <= steps
            or (not smoke and (steps != 8000 or interval != 250))):
        raise ValueError('Frozen8000updates/check250 required for real pilot')
    adapter = copy.deepcopy(c)
    adapter.pop('pilot')
    adapter['training'].pop('check_every', None)
    if not smoke:
        adapter['stage'] = 'sequence_recovery'
        adapter['recovery'] = {'phase': 'preflight'}
        adapter['training']['steps'] = 0
    checked = recovery.validate_config(adapter, member)
    checked.pop('recovery')
    checked.update(stage=c['stage'], pilot=q)
    checked['training'].update(steps=steps, check_every=interval)
    if not smoke:
        require_training_machine(member)
        if datetime.now(ZoneInfo('America/Los_Angeles')) >= datetime(2026, 11, 27, 12, tzinfo=ZoneInfo('America/Los_Angeles')):
            raise RuntimeError('November27noon cutoff passed; pilot inactive')
    return checked


def guard_work(run, remaining_seconds):
    now = datetime.now(ZoneInfo('America/Los_Angeles'))
    cutoff = datetime(2026, 11, 27, 12, tzinfo=ZoneInfo('America/Los_Angeles'))
    if now >= cutoff or (cutoff-now).total_seconds() < remaining_seconds:
        raise RuntimeError('Insufficient time before November27noon cutoff')
    used = run.metrics['prior_real_study_wall_seconds'] + time.perf_counter()-run.started
    if used+remaining_seconds+1800 > 7200:
        raise RuntimeError('Study budget exhausted; preserve confirmation reserve')


def preparation(root):
    p = _folder(root, PREPARE, '039 preparation')
    if file_hash(p/'run.json') != PREP_PINS[0] or file_hash(p/'metrics.json') != PREP_PINS[1]:
        raise ValueError('Pinned039 record/metrics changed')
    r = json.loads((p/'run.json').read_text())
    m = json.loads((p/'metrics.json').read_text())
    c = load_config(p/'config.yaml')
    numerical = [k for k in recovery.SOURCES if k != 'scripts/run_queue.py']
    if (r['status'] != 'ok' or r['device'] != 'mps' or r['dtype'] != 'float32'
            or not m['preparation_gate_passed'] or m['heldout_predictions'] != 0
            or r['config_hash'] != digest(c) or r['source_hash'] != digest(r['source_files'])
            or any(r['source_files'].get(k) != v for k, v in source_hashes(numerical).items())):
        raise ValueError('039 numerical sources/config/gates changed')
    for name, value in r['source_files'].items():
        if file_hash(p/'source'/name) != value:
            raise ValueError('039 source archive changed')
    if (p/'request.yaml').read_bytes() != (root/'queue/done/039-sequence-mask-preparation.yaml').read_bytes():
        raise ValueError('039 request changed')
    if json.loads((root/f'notes/runs/{PREPARE}.md').read_text().split('```json\n')[1].split('\n```')[0]) != m:
        raise ValueError('039 note metric mismatch')
    bank, _ = recovery.historical_inputs(root)
    if (torch.load(p/'bank.pt', map_location='cpu', weights_only=True) != bank
            or file_hash(p/'bank.pt') != m['bank_sha256'] or digest(bank) != m['bank_identity']
            or (p/'manifest.jsonl').read_text() != sequence.manifest(bank)
            or file_hash(p/'manifest.jsonl') != m['manifest_sha256']):
        raise ValueError('039 frozen inputs changed')
    for condition in sequence.CONDITIONS:
        for phase, suffix in (('overfit', 'overfit'), ('calibrate', 'calibration')):
            row = m['conditions'][condition][phase]
            resolved = load_config(p/f'{condition}-{phase}-config.yaml')
            cp_path = p/f'checkpoints/{condition}-{suffix}.pt'
            if (resolved != recovery.phase_config(c, phase) or digest(resolved) != row['resolved_config_hash']
                    or row['initial_parameter_hash'] != recovery.HISTORICAL_INITIAL or row['unique_parameters'] != 265863
                    or file_hash(cp_path) != row['checkpoint_id']):
                raise ValueError('039 phase/config/initialization/checkpoint changed')
            cp = torch.load(cp_path, map_location='cpu', weights_only=True)
            if (cp['condition'] != condition or cp['source_hash'] != r['source_hash']
                    or cp['config_hash'] != digest(resolved) or cp['bank_sha256'] != m['bank_sha256']
                    or not all(torch.isfinite(v).all() for v in cp['model'].values())):
                raise ValueError('039 checkpoint identity/finite check failed')
        row = m['conditions'][condition]['overfit']
        t = torch.load(p/f'traces/{condition}-overfit.pt', map_location='cpu', weights_only=True)
        x, y = sequence.overfit_inputs(bank, condition)
        if (file_hash(p/f'traces/{condition}-overfit.pt') != row['measurement']['trace_sha256']
                or file_hash(p/f'traces/{condition}-history.pt') != row['history_sha256']
                or not torch.equal(t['tokens'], x) or not torch.equal(t['targets'], y)
                or t['checkpoint_id'] != row['checkpoint_id'] or not all(torch.isfinite(t[k]).all() for k in ('logits', 'raw_halt_logits'))
                or row['train_accuracy'] != 1. or row['steps'] != 100 or row['unique_examples'] != 64):
            raise ValueError('039 tiny-fit gate/trace failed')
        if (t['logits'].argmax(-1) == y[:, None]).sum(0).tolist() != row['measurement']['correct_by_loop']:
            raise ValueError('039 fit metrics differ from trace')
        timing = m['conditions'][condition]['calibrate']
        times = timing['step_seconds']
        g = torch.Generator().manual_seed(566)
        for _ in range(520):
            torch.randperm(3456, generator=g)
        if (timing['warmup_steps'] != 20 or timing['measured_steps'] != len(times) or len(times) != 500
                or timing['updates'] != 520 or timing['cap'] != 8 or timing['presented_examples'] != 3456
                or timing['unique_examples'] != 1050 or any(not math.isfinite(v) or v <= 0 for v in times)
                or timing['seconds_per_step'] != sum(times)/500 or timing['measured_wall_seconds'] != sum(times)
                or timing['index_rng_state_sha256'] != hashlib.sha256(g.get_state().numpy().tobytes()).hexdigest()):
            raise ValueError('039 fresh calibration incomplete')
    return bank, m, r


def make_inputs(config, bank):
    smoke = config['stage'] == 'smoke'
    result = {}
    for pool, name in (('train', 'train'), ('selection', 'selection'), ('pseudo_ood', 'pseudo_ood')):
        if smoke:
            rows = bank['sequences']['train']
            if pool == 'train':
                x, _ = sequence.training_inputs(bank, 'parallel', config['data']['train_examples'])
                indices = [rows.index(sequence.decode_sequence(v.tolist())) for v in x]
            else:
                indices = [i for k in (3, 4) for i in [j for j, s in enumerate(rows) if len(s) == k][:(2 if pool == 'selection' else 3)]]
            xs, _ = sequence.inputs(bank, 'parallel', indices)
            targets = {k: sequence.inputs(bank, k, indices)[1] for k in sequence.CONDITIONS}
        else:
            rows = bank['sequences'][name]
            xs = torch.tensor([sequence.encode_sequence(v) for v in rows], dtype=torch.long)
            targets = {k: torch.tensor(bank['targets'][name][k], dtype=torch.long) for k in sequence.CONDITIONS}
        result[pool] = dict(tokens=xs, targets=targets, lengths=xs.eq(6).nonzero()[:, 1])
    x, _ = sequence.training_inputs(bank, 'parallel', config['data']['train_examples'] if smoke else None)
    result['train_fit'] = dict(tokens=x, lengths=x.eq(6).nonzero()[:, 1],
        targets={k: sequence.training_inputs(bank, k, config['data']['train_examples'] if smoke else None)[1] for k in sequence.CONDITIONS})
    return result


def summarize(logits, targets, lengths):
    if (logits.ndim != 3 or logits.shape != (len(targets), 16, 6) or len(targets) < 1
            or lengths.shape != targets.shape or not torch.isfinite(logits).all()
            or any(k not in range(1, 7) for k in lengths.tolist())):
        raise ValueError('Finite aligned16loop trace at lengths1..6 required')
    def stats(mask):
        q, y = logits[mask], targets[mask]
        correct = q.argmax(-1).eq(y[:, None])
        true = q.gather(2, y[:, None, None].expand(-1, 16, 1)).squeeze(-1)
        others = q.clone().scatter(2, y[:, None, None].expand(-1, 16, 1), -float('inf'))
        return dict(examples=len(y), correct_by_loop=correct.sum(0).tolist(), accuracy_by_loop=correct.double().mean(0).tolist(),
            cross_entropy_by_loop=[float(F.cross_entropy(q[:, i], y)) for i in range(16)],
            mean_true_probability_by_loop=q.softmax(-1).gather(2, y[:, None, None].expand(-1, 16, 1)).mean(0).squeeze(-1).tolist(),
            mean_logit_margin_by_loop=(true-others.amax(-1)).mean(0).tolist(),
            overthinking_flips_by_transition=(correct[:, :-1] & ~correct[:, 1:]).sum(0).tolist())
    out = stats(torch.ones(len(targets), dtype=torch.bool))
    out['by_length'] = {str(k): stats(lengths == k) for k in sorted(set(lengths.tolist()))}
    out['macro_ce_by_loop'] = [sum(v['cross_entropy_by_loop'][i] for v in out['by_length'].values())/len(out['by_length']) for i in range(16)]
    out.update(trace_executed_loops=16, trace_block_evaluations=16*len(targets))
    return out


def summarize_opportunity(logits, targets, lengths):
    stats = summarize(logits, targets, lengths)
    if set(lengths.tolist()) != {3, 4}:
        raise ValueError('Opportunity uses selection lengths3/4 only')
    accuracy = stats['accuracy_by_loop']
    best_fixed = next(i+1 for i, a in enumerate(accuracy) if a >= accuracy[7]-.02)
    correct = logits.argmax(-1).eq(targets[:, None])
    stable = correct.flip(1).long().cumprod(1).flip(1).bool()
    exists = stable.any(1)
    earliest = torch.where(exists, stable.long().argmax(1)+1, 16)
    early = int((exists & (earliest < best_fixed)).sum())
    late = int((exists & (earliest >= best_fixed)).sum())
    mean = float(earliest.double().mean())
    return dict(best_fixed_steps=best_fixed, earliest_stable_steps=earliest.tolist(), stable_correct=exists.tolist(),
        oracle_mean_steps=mean, early_count=early, late_count=late, examples=len(targets),
        gate_passed=(early >= .1*len(targets) and late >= .1*len(targets) and mean <= .8*best_fixed
                     and all(stats['by_length'][str(k)]['accuracy_by_loop'][15] >= .9 for k in (3, 4))),
        oracle_analysis_only=True)


@torch.no_grad()
def selection_stats(model, data, condition, batch_size):
    device = next(model.parameters()).device
    logits = torch.cat([model.rollout(x.to(device), 8)[0][:, -1].cpu() for x in data['tokens'].split(batch_size)])
    y, lengths = data['targets'][condition], data['lengths']
    rows = {str(k): dict(accuracy=float(logits[lengths == k].argmax(-1).eq(y[lengths == k]).double().mean()),
                cross_entropy=float(F.cross_entropy(logits[lengths == k], y[lengths == k]))) for k in (3, 4)}
    return dict(macro_ce=sum(v['cross_entropy'] for v in rows.values())/2,
                pooled_ce=float(F.cross_entropy(logits, y)), by_length=rows)


def fit(config, data, condition, run, device):
    model = recovery.model_for(config, device)
    t = config['training']
    row = run.metrics['conditions'][condition] = dict(initial_parameter_hash=_parameter_hash(model),
        unique_parameters=sum(p.numel() for p in model.parameters()), progress=[])
    x, y = data['train_fit']['tokens'], data['train_fit']['targets'][condition]
    val = data['selection']
    best = float('inf')
    def checkpoint(role, step):
        torch.save(dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, condition=condition,
            steps=step, config_hash=digest(config), source_hash=run.record['source_hash'], bank_sha256=run.metrics['bank_sha256']),
            run.path/f'checkpoints/{condition}-{role}.pt')
    def check(value):
        nonlocal best
        info = selection_stats(model, val, condition, t['batch_size'])
        value.update(selection_macro_ce=info['macro_ce'], selection_pooled_ce=info['pooled_ce'], selection_by_length=info['by_length'])
        row['progress'].append(value)
        if info['macro_ce'] < best:
            best = info['macro_ce']
            row.update(selected_step=value['step'], selected_macro_ce=best)
            checkpoint('selected', value['step'])
        print(f"{condition} step={value['step']} macro_selection_CE={info['macro_ce']:.6f} k3={info['by_length']['3']['accuracy']:.4f} k4={info['by_length']['4']['accuracy']:.4f}", flush=True)
        run.save()
    def present(batch, step):
        if config['stage'] != 'smoke':
            guard_work(run, 0.)
        return batch.to(device)
    trained = train_steps(model, x, y.to(device), steps=t['steps'], batch_size=t['batch_size'], learning_rate=t['learning_rate'],
        cap=8, seed=config['seed'], weight_decay=t['weight_decay'], gradient_clip_norm=t['gradient_clip_norm'],
        check_every=t['check_every'], callback=check,
        validation=(val['tokens'].to(device), val['targets'][condition].to(device)), batch_transform=present)
    checkpoint('final', trained['steps'])
    history = run.path/f'traces/{condition}-history.pt'
    torch.save({k: v for k, v in trained.items() if k != 'optimizer'}, history)
    row.update(steps=trained['steps'], history_sha256=file_hash(history), horizon_sequence_sha256=digest(trained['horizon_history']),
        index_rng_state_sha256=hashlib.sha256(trained['index_rng_state'].numpy().tobytes()).hexdigest(), training_seconds=trained['training_seconds'])
    counts = torch.bincount(data['train']['targets'][condition], minlength=6)
    row['constant_baseline'] = dict(unique_training_label_counts=counts.tolist(), selected_class=int(counts.argmax()))
    run.save()


def evaluate(config, data, condition, run, device):
    row = run.metrics['conditions'][condition]
    for role in ('selected', 'final'):
        path = run.path/f'checkpoints/{condition}-{role}.pt'
        cp = torch.load(path, map_location='cpu', weights_only=True)
        if cp['config_hash'] != digest(config) or cp['source_hash'] != run.record['source_hash'] or cp['bank_sha256'] != run.metrics['bank_sha256'] or cp['condition'] != condition:
            raise ValueError('Pilot checkpoint identity mismatch')
        model = recovery.model_for(config, device)
        model.load_state_dict(cp['model'])
        model.eval()
        result = row[role] = dict(step=cp['steps'], checkpoint_id=file_hash(path))
        for pool in ('train', 'selection', 'pseudo_ood'):
            if config['stage'] != 'smoke':
                guard_work(run, 0.)
            d = data[pool]
            measured = measure(model, (d['tokens'], d['targets'][condition]), 16, config['training']['batch_size'],
                               run.path/f'traces/{condition}-{role}-{pool}.pt', result['checkpoint_id'])
            trace = torch.load(run.path/f'traces/{condition}-{role}-{pool}.pt', map_location='cpu', weights_only=True)
            result[pool] = summarize(trace['logits'], trace['targets'], d['lengths'])
            result[pool].update(trace_sha256=measured['trace_sha256'], constant_accuracy=float(
                d['targets'][condition].eq(row['constant_baseline']['selected_class']).double().mean()))
            if pool == 'selection':
                result['opportunity'] = summarize_opportunity(trace['logits'], trace['targets'], d['lengths'])
        run.save()


def learning_passes(row):
    selected = row['selected']
    recent = row['progress'][-4:]
    if len(recent) != 4:
        return False
    return (all(selected['selection']['by_length'][str(k)]['accuracy_by_loop'][7] >= .9 for k in (3, 4))
        and all(selected['train']['by_length'][str(k)]['accuracy_by_loop'][7] >= .98 for k in range(1, 5))
        and all(min(v['selection_by_length'][str(k)]['accuracy'] for v in recent) >= .9
                and max(v['selection_by_length'][str(k)]['accuracy'] for v in recent)-min(v['selection_by_length'][str(k)]['accuracy'] for v in recent) <= .02+1e-12 for k in (3, 4)))


def check_smoke(config, root):
    p = _folder(root, config['pilot']['smoke_run'], 'pilot smoke')
    r = json.loads((p/'run.json').read_text())
    m = json.loads((p/'metrics.json').read_text())
    c = load_config(p/'config.yaml')
    if (r['status'] != 'ok' or r['device'] != 'cpu' or c['stage'] != 'smoke' or m.get('experiment') != EXPERIMENT
            or not m.get('gate_passed') or m.get('candidate_gate_passed') is not False or m.get('confirmation_predictions') != 0
            or r['source_hash'] != digest(r['source_files']) or r['config_hash'] != digest(c)
            or any(r['source_files'].get(k) != v for k, v in source_hashes(SOURCES).items())):
        raise ValueError('Current pilot CPU smoke required')
    validate_config(c, LEAD)
    for name, value in r['source_files'].items():
        if file_hash(p/'source'/name) != value:
            raise ValueError('Pilot smoke archive changed')
    bank = sequence.build_bank()
    if file_hash(p/'bank.pt') != m['bank_sha256'] or torch.load(p/'bank.pt', map_location='cpu', weights_only=True) != bank:
        raise ValueError('Pilot smoke bank changed')
    data = make_inputs(c, bank)
    for condition in sequence.CONDITIONS:
        for role in ('selected', 'final'):
            row = m['conditions'][condition][role]
            if file_hash(p/f'checkpoints/{condition}-{role}.pt') != row['checkpoint_id']:
                raise ValueError('Pilot smoke checkpoint changed')
            for pool in ('train', 'selection', 'pseudo_ood'):
                path = p/f'traces/{condition}-{role}-{pool}.pt'
                if file_hash(path) != row[pool]['trace_sha256']:
                    raise ValueError('Pilot smoke trace changed')
                trace = torch.load(path, map_location='cpu', weights_only=True)
                if (not torch.equal(trace['tokens'], data[pool]['tokens']) or not torch.equal(trace['targets'], data[pool]['targets'][condition])
                        or trace['checkpoint_id'] != row['checkpoint_id'] or not torch.isfinite(trace['logits']).all()
                        or not torch.isfinite(trace['raw_halt_logits']).all()):
                    raise ValueError('Pilot smoke trace boundary/finite check failed')


def run_pilot(config, run, member):
    c = validate_config(config, member)
    smoke = c['stage'] == 'smoke'
    run.config = c
    run.record.update(config_hash=digest(c), stage=c['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
    run.metrics.update(experiment=EXPERIMENT, phase='smoke' if smoke else 'pilot', stage='auxiliary_pilot',
        selection_rule='earliest minimum equal-length3/4 macroCE atcap8', confirmation_predictions=0,
        candidate_gate_passed=False, halting_head_trained=False, conditions={})
    if smoke:
        bank = sequence.build_bank()
    else:
        bank, prepared, record = preparation(run.root)
        check_smoke(c, run.root)
        seconds = {k: prepared['conditions'][k]['calibrate']['seconds_per_step'] for k in sequence.CONDITIONS}
        updates = resolve_solver_budget(seconds)
        if c['training']['steps'] != updates:
            raise ValueError('Pilot budget differs from frozen calibration rule')
        estimate = updates*sum(seconds.values())
        run.metrics.update(prepare_run=PREPARE, cap8_equivalent_training_estimate_seconds=estimate,
            prior_real_study_wall_seconds=record['wall_seconds'], study_limit_seconds=7200, reserved_confirmation_seconds=1800)
        guard_work(run, 1.25*estimate)
    torch.save(bank, run.path/'bank.pt')
    run.metrics.update(bank_sha256=file_hash(run.path/'bank.pt'), bank_identity=digest(bank))
    data = make_inputs(c, bank)
    run.metrics['populations'] = {k: dict(examples=len(v['tokens']), unique_examples=len(torch.unique(v['tokens'], dim=0))) for k, v in data.items()}
    run.metrics['population_note'] = ('All CPU smoke pools are TRAINING strings, including selection/proxy-shaped fixtures.' if smoke
        else 'Train fit3456presentations/1050unique; evaluation train1050unique; selection252unique3/4; proxy200at5/6. No confirmation predictions.')
    device = select_device(c['training']['device'])
    run.record.update(device=str(device), dtype='float32', model_class='MaskedSequenceTransformer')
    for name in ('checkpoints', 'traces'):
        (run.path/name).mkdir()
    for index, condition in enumerate(sequence.CONDITIONS):
        if not smoke:
            guard_work(run, 1.25*c['training']['steps']*sum(seconds[k] for k in sequence.CONDITIONS[index:]))
        print(f'masked sequence pilot {condition}', flush=True)
        fit(c, data, condition, run, device)
    for key in ('initial_parameter_hash', 'unique_parameters', 'steps', 'horizon_sequence_sha256', 'index_rng_state_sha256'):
        if len({run.metrics['conditions'][k][key] for k in sequence.CONDITIONS}) != 1:
            raise ValueError(f'Paired pilot mismatch: {key}')
    run.metrics['evaluation_order'] = 'Both fits/checkpoints frozen before16loop/proxy evaluation'
    for condition in sequence.CONDITIONS:
        evaluate(c, data, condition, run, device)
    run.metrics['learning_gate_by_condition'] = {k: not smoke and learning_passes(run.metrics['conditions'][k]) for k in sequence.CONDITIONS}
    run.metrics['opportunity_gate_by_condition'] = {k: not smoke and run.metrics['conditions'][k]['selected']['opportunity']['gate_passed'] for k in sequence.CONDITIONS}
    run.metrics.update(gate_passed=True, candidate_gate_passed=not smoke and all(run.metrics['learning_gate_by_condition'].values()) and all(run.metrics['opportunity_gate_by_condition'].values()))
    run.record['interpretation'] = 'Auxiliary sequence solver screen; selected/final kept distinct, raw halt head untrained.16looptrace prefixes are not separately executed latency. No graph claim.'
    run.record['follow_ups'] = 'Stop and inspect reliable-learning/opportunity gates before any halting implementation/run; reserved confirmation and OOD7–12 untouched.'
    return run.metrics
