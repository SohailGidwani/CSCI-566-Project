"""Padding-only auxiliary preparation. Historical038 and legacy runners stay immutable."""
import copy
from datetime import datetime
import json
from zoneinfo import ZoneInfo

import torch
import yaml
from src import sequence_diagnostic as sequence
from src.binding_ablation import _folder, _parameter_hash, source_hashes
from src.models.masked_sequence import MaskedSequenceTransformer
from src.runtime import LEAD, digest, load_config, require_training_machine, seed_all, select_device
from src.serialization import file_hash, calibrate_arm
from src.sequence_diagnostic import fit_tiny, save_checkpoint, training_inputs

EXPERIMENT = 'sequence-pad-mask-v1'
HISTORICAL_INITIAL = '5e849177d9c1e6adb381fb7f17a5b0130b60e0e1f24cc722a7f14f4e9067cfe2'
HISTORY = {
    '20261121-195049-c184a026': ('6671974108c7e67475503cd49aecd7f4ee8c2554c18036747488078332f5f0da', '302d13990f7da1ef259d01117aaf623b9a52b6a49727490b47bf6ff859d1b80d'),
    '20261121-195422-885e9313': ('319e7e8c59acdae575b20f5bd4dcc64d238e862db7194393c80b680b5c0d896d', '15391256e565c99cf32130aae5124443500424af3330fa34d10cf4d495ee446d'),
}
SOURCES = tuple(dict.fromkeys((*sequence.SOURCES, 'src/models/masked_sequence.py',
    'src/sequence_recovery.py', 'scripts/adaptive_sequence.py')))


def validate_config(config, member):
    c = copy.deepcopy(config)
    smoke = c['stage'] == 'smoke'
    q = c.setdefault('recovery', {'phase': 'smoke'}) if smoke else c['recovery']
    expected = {'phase'} if q.get('phase') in ('smoke', 'preflight') else {'phase', 'preflight_run', 'smoke_run'}
    if (set(q) != expected or q.get('phase') not in (('smoke',) if smoke else ('preflight', 'prepare'))
            or (not smoke and c['stage'] != 'sequence_recovery') or 'sequence' in c):
        raise ValueError('Only masked smoke/preflight/preparation is active; pilot requires later evidence')
    # Reuse the frozen sequence shape/optimization validator without activating its old runner or hardware gate.
    adapter = copy.deepcopy(c)
    adapter.pop('recovery')
    adapter['stage'] = 'smoke' if smoke else 'sequence_diagnostic'
    adapter['sequence'] = {'phase': 'smoke' if smoke else 'preflight'}
    checked = sequence.validate_config(adapter, member)
    checked.pop('sequence')
    checked.update(stage=c['stage'], recovery=q)
    if not smoke and q['phase'] == 'prepare':
        require_training_machine(member)
        if datetime.now(ZoneInfo('America/Los_Angeles')) >= datetime(2026, 11, 27, 12, tzinfo=ZoneInfo('America/Los_Angeles')):
            raise RuntimeError('November27noon cutoff passed; preparation inactive')
    return checked


def historical_inputs(root):
    banks = []
    identities = {}
    numerical = tuple(k for k in sequence.SOURCES if k != 'scripts/run_queue.py')
    for rid, (record_hash, metrics_hash) in HISTORY.items():
        p = _folder(root, rid, 'historical038')
        if file_hash(p/'run.json') != record_hash or file_hash(p/'metrics.json') != metrics_hash:
            raise ValueError('Pinned historical evidence changed')
        r = json.loads((p/'run.json').read_text())
        m = json.loads((p/'metrics.json').read_text())
        if (r['config_hash'] != digest(load_config(p/'config.yaml')) or r['source_hash'] != digest(r['source_files'])
                or any(r['source_files'].get(k) != v for k, v in source_hashes(numerical).items())):
            raise ValueError('Historical numerical source/config changed')
        # The pinned record admits its exact old dispatcher; no historical numerical edits are accepted.
        for name, value in r['source_files'].items():
            if file_hash(p/'source'/name) != value:
                raise ValueError('Historical source archive changed')
        if file_hash(p/'bank.pt') != m['bank_sha256'] or file_hash(p/'manifest.jsonl') != m['manifest_sha256']:
            raise ValueError('Historical inputs changed')
        bank = torch.load(p/'bank.pt', map_location='cpu', weights_only=True)
        sequence.validate_bank(bank)
        if (p/'manifest.jsonl').read_text() != sequence.manifest(bank):
            raise ValueError('Historical manifest differs from bank')
        banks.append(bank)
        identities[rid] = dict(record_sha256=record_hash, metrics_sha256=metrics_hash)
        if r['status'] == 'failed':
            row = m['conditions']['parallel']['overfit']
            if (m['heldout_predictions'] != 0 or set(m['conditions']['parallel']) != {'overfit'}
                    or m['conditions']['sequential'] != {} or row['initial_parameter_hash'] != HISTORICAL_INITIAL
                    or (p/'request.yaml').read_bytes() != (root/'queue/failed/038-sequence-preparation.yaml').read_bytes()):
                raise ValueError('Historical038 failure/boundary changed')
            for relative, value in ((f'checkpoints/parallel-overfit.pt', row['checkpoint_id']),
                    ('traces/parallel-overfit.pt', row['measurement']['trace_sha256']),
                    ('traces/parallel-history.pt', row['history_sha256'])):
                if file_hash(p/relative) != value:
                    raise ValueError('Historical038 checkpoint/trace changed')
            trace = torch.load(p/'traces/parallel-overfit.pt', map_location='cpu', weights_only=True)
            x, y = sequence.overfit_inputs(bank, 'parallel')
            if not torch.equal(trace['tokens'], x) or not torch.equal(trace['targets'], y):
                raise ValueError('Historical038 training inputs/labels differ')
        note = (root/f'notes/runs/{rid}.md').read_text()
        if json.loads(note.split('```json\n')[1].split('\n```')[0]) != m:
            raise ValueError('Historical note metric mismatch')
    if banks[0] != banks[1]:
        raise ValueError('038 and its preflight used different banks')
    return banks[0], identities


def model_for(config, device):
    seed_all(config['seed'], config['training']['cpu_threads'])
    m = config['model']
    model = MaskedSequenceTransformer(m['width'], m['attention_heads'], m['ffn_width'], m['dropout']).to(device)
    if config['stage'] != 'smoke' and _parameter_hash(model) != HISTORICAL_INITIAL:
        raise ValueError('Masked initialization differs from historical038')
    return model


def phase_config(config, phase):
    c = copy.deepcopy(config)
    smoke = c['stage'] == 'smoke'
    c['training'].update(steps=c['training']['steps'] if smoke else (1500 if phase == 'overfit' else 500),
        check_every=min(8, c['training']['steps']) if smoke else 50,
        learning_rate=.003 if phase == 'overfit' else .0003, fixed_horizon=4 if phase == 'overfit' else 8)
    if phase == 'calibrate':
        c['training']['warmup_steps'] = 1 if smoke else 20
    return c


def verify_evidence(root, rid, phase):
    p = _folder(root, rid, phase)
    r = json.loads((p/'run.json').read_text())
    m = json.loads((p/'metrics.json').read_text())
    c = load_config(p/'config.yaml')
    if (r['status'] != 'ok' or m.get('experiment') != EXPERIMENT or m.get('phase') != phase
            or m.get('gate_passed') is not True or m.get('heldout_predictions') != 0
            or r['config_hash'] != digest(c) or r['source_hash'] != digest(r['source_files'])
            or any(r['source_files'].get(k) != v for k, v in source_hashes(SOURCES).items())):
        raise ValueError('Missing, failed or stale masked preparation evidence')
    for name, value in r['source_files'].items():
        if file_hash(p/'source'/name) != value:
            raise ValueError('Masked source archive changed')
    if file_hash(p/'bank.pt') != m['bank_sha256'] or file_hash(p/'manifest.jsonl') != m['manifest_sha256']:
        raise ValueError('Masked bank/manifest changed')
    bank = torch.load(p/'bank.pt', map_location='cpu', weights_only=True)
    sequence.validate_bank(bank)
    if (p/'manifest.jsonl').read_text() != sequence.manifest(bank):
        raise ValueError('Masked manifest differs from bank')
    if phase == 'preflight':
        validate_config(c, LEAD)
        if c['recovery']['phase'] != 'preflight' or m.get('model_executions') != 0 or m.get('optimizer_steps') != 0:
            raise ValueError('Preflight must be data-only')
    elif phase == 'smoke':
        if c['stage'] != 'smoke' or r['device'] != 'cpu' or set(m.get('conditions', {})) != set(sequence.CONDITIONS):
            raise ValueError('Both-operator bounded CPU smoke required')
        validate_config(c, LEAD)
        initial = []
        for condition in sequence.CONDITIONS:
            for current, suffix in (('overfit', 'overfit'), ('calibrate', 'calibration')):
                row = m['conditions'][condition][current]
                initial.append(row['initial_parameter_hash'])
                resolved = load_config(p/f'{condition}-{current}-config.yaml')
                path = p/f'checkpoints/{condition}-{suffix}.pt'
                if (resolved != phase_config(c, current) or digest(resolved) != row['resolved_config_hash']
                        or file_hash(path) != row['checkpoint_id']):
                    raise ValueError('Masked smoke checkpoint/config changed')
                cp = torch.load(path, map_location='cpu', weights_only=True)
                if (cp['condition'] != condition or cp['source_hash'] != r['source_hash']
                        or cp['config_hash'] != digest(resolved) or cp['bank_sha256'] != m['bank_sha256']
                        or not all(torch.isfinite(v).all() for v in cp['model'].values())):
                    raise ValueError('Masked checkpoint identity or finite-weight check failed')
            row = m['conditions'][condition]['overfit']
            trace_path = p/f'traces/{condition}-overfit.pt'
            if (file_hash(trace_path) != row['measurement']['trace_sha256']
                    or file_hash(p/f'traces/{condition}-history.pt') != row['history_sha256']):
                raise ValueError('Masked smoke traces changed')
            t = torch.load(trace_path, map_location='cpu', weights_only=True)
            x, y = sequence.overfit_inputs(bank, condition, c['data']['train_examples'])
            if (not torch.equal(t['tokens'], x) or not torch.equal(t['targets'], y)
                    or t['checkpoint_id'] != row['checkpoint_id'] or t['logits'].shape != (len(x), 4, 6)
                    or t['raw_halt_logits'].shape != (len(x), 4)
                    or not all(torch.isfinite(t[k]).all() for k in ('logits', 'raw_halt_logits'))):
                raise ValueError('Masked trace identity/shape/finite check failed')
            correct = (t['logits'].argmax(-1) == y[:, None]).sum(0).tolist()
            if correct != row['measurement']['correct_by_loop'] or row['train_accuracy'] != correct[-1]/len(x):
                raise ValueError('Masked smoke metrics differ from raw trace')
            row = m['conditions'][condition]['calibrate']
            times = row['step_seconds']
            if (len(times) != c['training']['steps'] or row['measured_steps'] != len(times)
                    or row['warmup_steps'] != 1 or not all(0 < v < float('inf') for v in times)
                    or row['seconds_per_step'] != sum(times)/len(times)):
                raise ValueError('Masked smoke timing incomplete')
        if len(set(initial)) != 1:
            raise ValueError('Masked smoke initialization mismatch')
    else:
        raise ValueError('Only preflight/smoke prerequisites supported')
    return bank, m, c


def preparation_inputs(config, root):
    verify_evidence(root, config['recovery']['smoke_run'], 'smoke')
    bank, _, prior = verify_evidence(root, config['recovery']['preflight_run'], 'preflight')
    historical, _ = historical_inputs(root)
    if bank != historical or any(config[k] != prior[k] for k in ('data', 'model', 'training', 'seed', 'conditions')):
        raise ValueError('Masked preparation differs from frozen inputs/protocol')
    return bank


def run_recovery(config, run, member):
    c = validate_config(config, member)
    phase = c['recovery']['phase']
    smoke = c['stage'] == 'smoke'
    run.config = c
    run.record.update(config_hash=digest(c), stage=c['stage'])
    (run.path/'config.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
    run.metrics.update(experiment=EXPERIMENT, phase=phase, stage='auxiliary_pilot', split='training_only',
        heldout_predictions=0, preparation_gate_passed=False, mask='PAD7keys at every loop',
        graph_learning_gate_cleared=False, model_executions=0, optimizer_steps=0)
    if phase == 'prepare':
        bank = preparation_inputs(c, run.root)
    elif smoke:
        bank = sequence.build_bank()
    else:
        bank, identities = historical_inputs(run.root)
        run.metrics['historical_evidence'] = identities
    torch.save(bank, run.path/'bank.pt')
    (run.path/'manifest.jsonl').write_text(sequence.manifest(bank))
    run.metrics.update(bank_sha256=file_hash(run.path/'bank.pt'), bank_identity=digest(bank),
        manifest_sha256=file_hash(run.path/'manifest.jsonl'), tables=bank['tables'],
        unique_counts={k: len(v) for k, v in bank['sequences'].items()})
    if phase == 'preflight':
        run.record.update(device='cpu', dtype='int64', interpretation='Historical038 and unchanged paired sequence bank verified; no model execution.')
        run.metrics['gate_passed'] = True
        return run.metrics
    device = select_device(c['training']['device'])
    run.record.update(device=str(device), dtype='float32', model_class='MaskedSequenceTransformer')
    for name in ('checkpoints', 'traces'):
        (run.path/name).mkdir()
    run.metrics['conditions'] = {k: {} for k in sequence.CONDITIONS}
    initial = []
    for current in ('overfit', 'calibrate'):
        for condition in sequence.CONDITIONS:
            model = model_for(c, device)
            run.metrics['model_executions'] += 1
            row = run.metrics['conditions'][condition][current] = dict(
                initial_parameter_hash=_parameter_hash(model), unique_parameters=sum(p.numel() for p in model.parameters()))
            initial.append(row['initial_parameter_hash'])
            resolved = phase_config(c, current)
            (run.path/f'{condition}-{current}-config.yaml').write_text(yaml.safe_dump(resolved, sort_keys=False))
            row['resolved_config_hash'] = digest(resolved)
            print(f'masked sequence {condition} {current}', flush=True)
            if current == 'overfit':
                row.update(fit_tiny(model, bank, resolved, condition, run, row))
                run.metrics['optimizer_steps'] += row.get('steps', 0)
                run.save()
                if not smoke and row['train_accuracy'] != 1.:
                    raise RuntimeError(f'{condition} masked sequence overfit failed; all calibration blocked')
            else:
                x, y = training_inputs(bank, condition, c['data']['train_examples'] if smoke else None)
                calibrate_arm(model, (x, y), resolved, 'fixed', run, row)
                row.update(updates=row['warmup_steps']+row['measured_steps'], presented_examples=len(x),
                    unique_examples=len(torch.unique(x, dim=0)),
                    batch_policy='fixed sequences; CPU sampling/transfer/forward/backward/update timed; no augmentation')
                row['checkpoint_id'] = save_checkpoint(model, resolved, condition, 'calibration', run)
                run.metrics['optimizer_steps'] += row['updates']
            run.save()
    if len(set(initial)) != 1 or len({run.metrics['conditions'][k]['calibrate']['index_rng_state_sha256'] for k in sequence.CONDITIONS}) != 1:
        raise ValueError('Masked paired fresh initialization/sampling mismatch')
    run.metrics.update(gate_passed=True, preparation_gate_passed=not smoke)
    run.record['interpretation'] = 'Padding-only training fit and fresh timing; no held-out learning/adaptive stopping claim.'
    run.record['follow_ups'] = 'Verify both overfit gates/timings before resolving one pilot budget. No automatic pilot, halting or OOD.'
    return run.metrics
