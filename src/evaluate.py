"""ID-only fixed forced traces. Halting policy comparison follows next gate."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.data.encode import encode
from src.data.generator import make_dataset
from src.models.recurrent import RecurrentTransformer
from src.runtime import (ROOT, load_config, require_training_machine,
                         require_smoke_limits, seed_all, select_device, synchronize)


def _load_json(path):
    return json.loads(Path(path).read_text())


def _cap_accuracy(loops, cap):
    if not loops or len(loops) < cap:
        return None
    return loops[cap - 1]


def _put(dest, key, value, missing, label):
    if value is None:
        missing.append(label)
    else:
        dest[key] = value


def _selected_from_metrics(info, analysis=None):
    """Selected-checkpoint fields from a training metrics condition (+ optional analysis)."""
    selected, missing = {}, []
    analysis = analysis or {}
    step = (info.get('selection') or {}).get('best_step')
    if step is None:
        step = analysis.get('selected_step')
    _put(selected, 'step', step, missing, 'selected.step')

    train = info.get('selected_checkpoint_train_accuracy')
    if train is None:
        train = info.get('train_accuracy')
    if train is None:
        train = analysis.get('selected_training_cap8')
    if train is None:
        train = _cap_accuracy(info.get('training_accuracy_by_loop'), 8)
    _put(selected, 'train_cap8', train, missing, 'selected.train_cap8')

    val = info.get('validation_id') or info.get('validation') or {}
    loops = val.get('accuracy_by_loop') if isinstance(val, dict) else None
    id8 = _cap_accuracy(loops, 8)
    if id8 is None:
        id8 = analysis.get('selected_id_cap8')
    _put(selected, 'id_cap8', id8, missing, 'selected.id_cap8')

    id16 = _cap_accuracy(loops, 16)
    if id16 is None:
        id16 = analysis.get('selected_id_cap16')
    if id16 is not None:
        selected['id_cap16'] = id16
    else:
        missing.append('selected.id_cap16')

    ce = (info.get('selection') or {}).get('best_loss')
    if ce is None:
        ce = analysis.get('selected_id_ce')
    if ce is not None:
        selected['selection_ce'] = ce
    else:
        missing.append('selected.selection_ce')
    return selected, missing


def _selected_from_diagnostic(role):
    selected, missing = {}, []
    _put(selected, 'step', role.get('step'), missing, 'selected.step')
    train_loops = (role.get('training') or {}).get('accuracy_by_loop')
    id_loops = (role.get('validation_id') or {}).get('accuracy_by_loop')
    _put(selected, 'train_cap8', _cap_accuracy(train_loops, 8), missing, 'selected.train_cap8')
    _put(selected, 'id_cap8', _cap_accuracy(id_loops, 8), missing, 'selected.id_cap8')
    id16 = _cap_accuracy(id_loops, 16)
    if id16 is not None:
        selected['id_cap16'] = id16
    else:
        missing.append('selected.id_cap16')
    missing.append('selected.selection_ce')
    return selected, missing


def _final_from_checkpoint_fields(info):
    final, missing = {'status': 'evaluated'}, []
    _put(final, 'step', info.get('steps'), missing, 'final.step')
    _put(final, 'train_cap8', info.get('final_checkpoint_train_accuracy'), missing, 'final.train_cap8')
    _put(final, 'id_cap8', info.get('final_checkpoint_validation_accuracy'), missing, 'final.id_cap8')
    # Scalar logger fields are cap-8 only; record the absent cap-16 explicitly.
    missing.append('final.id_cap16')
    return final, missing


def _final_from_diagnostic(role):
    final, missing = {'status': 'evaluated'}, []
    _put(final, 'step', role.get('step'), missing, 'final.step')
    train_loops = (role.get('training') or {}).get('accuracy_by_loop')
    id_loops = (role.get('validation_id') or {}).get('accuracy_by_loop')
    _put(final, 'train_cap8', _cap_accuracy(train_loops, 8), missing, 'final.train_cap8')
    _put(final, 'id_cap8', _cap_accuracy(id_loops, 8), missing, 'final.id_cap8')
    id16 = _cap_accuracy(id_loops, 16)
    if id16 is not None:
        final['id_cap16'] = id16
    else:
        missing.append('final.id_cap16')
    return final, missing


def _as_count_list(counts):
    """Normalize training class counts to six nonnegative ints; reject invalid types."""
    if isinstance(counts, list):
        values = counts
    elif isinstance(counts, dict):
        values = [counts.get(str(i), counts.get(i)) for i in range(6)]
    else:
        return None
    if len(values) != 6:
        return None
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if isinstance(value, float) and not value.is_integer():
            return None
        number = int(value)
        if number < 0:
            return None
        out.append(number)
    if sum(out) <= 0:
        return None
    return out


def _majority_class(counts):
    """Training-selected class: argmax of counts; smallest index on ties."""
    if not isinstance(counts, list) or len(counts) != 6:
        return None
    best, best_i = counts[0], 0
    for i, value in enumerate(counts):
        if value > best:
            best, best_i = value, i
    return best_i


_CANONICAL_BASELINE_SELECTION = 'global training-answer counts; smallest class on ties'


def _training_selected_provenance(baseline):
    """Require canonical training-selection text and class↔counts consistency."""
    selection = str(baseline.get('selection') or '').strip().lower()
    counts = _as_count_list(baseline.get('training_counts'))
    if counts is None:
        return False
    # Allow empty selection (canonicalized on emit) or the exact canonical phrase only.
    if selection and selection != _CANONICAL_BASELINE_SELECTION:
        return False
    expected = _majority_class(counts)
    cls = baseline.get('class')
    if not isinstance(cls, int) or isinstance(cls, bool):
        return False
    return expected is not None and cls == expected


def _constant_baseline(info, analysis=None):
    analysis = analysis or {}
    baseline = info.get('constant_baseline')
    if isinstance(baseline, dict) and 'class' in baseline and 'id_accuracy' in baseline:
        if not _training_selected_provenance(baseline):
            return None, ['constant_baseline']
        out = {'class': baseline['class'], 'id_accuracy': baseline['id_accuracy'],
               'selection': _CANONICAL_BASELINE_SELECTION,
               'training_counts': _as_count_list(baseline['training_counts'])}
        return out, []
    if 'training_selected_constant_class' in analysis and 'training_selected_constant_id_accuracy' in analysis:
        if 'training_answer_counts' not in analysis:
            return None, ['constant_baseline']
        counts = _as_count_list(analysis['training_answer_counts'])
        expected = _majority_class(counts) if counts is not None else None
        cls = analysis['training_selected_constant_class']
        if counts is None or not isinstance(cls, int) or isinstance(cls, bool) or expected is None or cls != expected:
            return None, ['constant_baseline']
        out = {'class': cls,
               'id_accuracy': analysis['training_selected_constant_id_accuracy'],
               'selection': _CANONICAL_BASELINE_SELECTION,
               'training_counts': counts}
        return out, []
    return None, ['constant_baseline']


def _validate_diagnostic(run_id, pilot_metrics, diagnostic_run_dir):
    """Join a diagnostic only with matching provenance and checkpoint agreement."""
    diag_dir = Path(diagnostic_run_dir)
    metrics = _load_json(diag_dir/'metrics.json')
    record = _load_json(diag_dir/'run.json') if (diag_dir/'run.json').is_file() else {}
    if record.get('status') not in (None, 'ok'):
        raise ValueError(f'Diagnostic run status is not ok: {record.get("status")!r}')
    if metrics.get('diagnostic') != 'selected_vs_final_checkpoint_replay':
        raise ValueError(f'Diagnostic type unsupported for join: {metrics.get("diagnostic")!r}')
    if metrics.get('manifest_replay_verified') is not True:
        raise ValueError('Diagnostic join requires manifest_replay_verified=True')
    metric_source = metrics.get('source_run')
    record_source = record.get('source_run')
    if metric_source is None and record_source is None:
        raise ValueError('Diagnostic missing source_run in metrics.json and run.json')
    if metric_source is not None and record_source is not None and metric_source != record_source:
        raise ValueError(
            f'Diagnostic source_run conflict: metrics={metric_source!r} run.json={record_source!r}')
    source = metric_source if metric_source is not None else record_source
    if source != run_id:
        raise ValueError(
            f'Diagnostic source_run {source!r} does not match pilot run_id {run_id!r}; refusing silent join')
    for name, pilot_info in (pilot_metrics.get('conditions') or {}).items():
        diag_cond = (metrics.get('conditions') or {}).get(name) or {}
        pilot_step = (pilot_info.get('selection') or {}).get('best_step')
        diag_selected = diag_cond.get('selected') or {}
        diag_final = diag_cond.get('final') or {}
        diag_step = diag_selected.get('step')
        if pilot_step is not None and diag_step is not None and int(pilot_step) != int(diag_step):
            raise ValueError(
                f'Diagnostic selected step {diag_step} != pilot selected step {pilot_step} for {name}')
        pilot_ckpt = pilot_info.get('checkpoint_id')
        diag_ckpt = diag_selected.get('checkpoint_id')
        if pilot_ckpt and diag_ckpt and pilot_ckpt != diag_ckpt:
            raise ValueError(f'Diagnostic selected checkpoint_id mismatch for {name}')
        if not pilot_ckpt or not diag_ckpt:
            raise ValueError(f'Diagnostic join requires selected checkpoint_id on pilot and diagnostic for {name}')
        pilot_last = pilot_info.get('last_checkpoint_id')
        diag_final_ckpt = diag_final.get('checkpoint_id')
        if not pilot_last or not diag_final_ckpt:
            raise ValueError(
                f'Diagnostic join requires final checkpoint_id and pilot last_checkpoint_id for {name}')
        if pilot_last != diag_final_ckpt:
            raise ValueError(f'Diagnostic final checkpoint_id mismatch for {name}')
    return metrics


def summarize_learning_failure(run_dir, diagnostic_run_dir=None):
    """Emit selected/final/constant_baseline triad from logged run artifacts (no .pt / training)."""
    run_dir = Path(run_dir)
    record = _load_json(run_dir/'run.json') if (run_dir/'run.json').is_file() else {}
    metrics = _load_json(run_dir/'metrics.json')
    analysis_root = _load_json(run_dir/'analysis.json') if (run_dir/'analysis.json').is_file() else {}
    analysis_conds = analysis_root.get('conditions', {}) if isinstance(analysis_root, dict) else {}
    run_id = record.get('run_id')
    diagnostic = None
    if diagnostic_run_dir is not None:
        if not run_id:
            raise ValueError('Cannot join diagnostic without pilot run.json run_id')
        diagnostic = _validate_diagnostic(run_id, metrics, diagnostic_run_dir)

    summary = {'run_id': run_id, 'stage': metrics.get('stage') or record.get('stage'),
               'conditions': {}}
    for name, info in metrics.get('conditions', {}).items():
        analysis = analysis_conds.get(name, {})
        missing = []
        # Selected: prefer training-run metrics; fall back to nested diagnostic role.
        if 'selection' in info or 'selected_checkpoint_train_accuracy' in info or 'train_accuracy' in info:
            selected, sel_missing = _selected_from_metrics(info, analysis)
        elif isinstance(info.get('selected'), dict) and 'training' in info['selected']:
            selected, sel_missing = _selected_from_diagnostic(info['selected'])
        else:
            selected, sel_missing = {}, ['selected.step', 'selected.train_cap8', 'selected.id_cap8',
                                         'selected.id_cap16', 'selected.selection_ce']
        missing.extend(sel_missing)

        # Final: never treat final_minibatch_loss as accuracy or as the selected checkpoint.
        diag_cond = (diagnostic or {}).get('conditions', {}).get(name, {}) if diagnostic else {}
        if 'final_checkpoint_train_accuracy' in info or 'final_checkpoint_validation_accuracy' in info:
            final, fin_missing = _final_from_checkpoint_fields(info)
        elif isinstance(diag_cond.get('final'), dict) and 'training' in diag_cond['final']:
            final, fin_missing = _final_from_diagnostic(diag_cond['final'])
        elif isinstance(info.get('final'), dict) and 'training' in info['final']:
            final, fin_missing = _final_from_diagnostic(info['final'])
        else:
            final, fin_missing = {'status': 'unevaluated'}, ['final.step', 'final.train_cap8', 'final.id_cap8']
        missing.extend(fin_missing)

        baseline, base_missing = _constant_baseline(info, analysis)
        missing.extend(base_missing)

        entry = {'selected': selected, 'final': final, 'missing': missing}
        if baseline is not None:
            entry['constant_baseline'] = baseline
        summary['conditions'][name] = entry
    return summary


def replay_source(config, run, member, source_task):
    """Validate provenance and regenerate the unchanged source bank before inference."""
    if config['stage'] == 'smoke':
        require_smoke_limits(config)
    else:
        require_training_machine(member)
    source_id = config.get('diagnostic_source_run', '')
    if not source_id or Path(source_id).name != source_id or source_id in ('.', '..'):
        raise ValueError('diagnostic_source_run must be a single run ID')
    source = run.root/'runs'/source_id
    record = json.loads((source/'run.json').read_text())
    source_config = load_config(source/'config.yaml')
    source_metrics = json.loads((source/'metrics.json').read_text())
    if record['status'] != 'ok' or source_metrics.get('diagnostic') != source_task:
        raise ValueError(f'Diagnostic requires a completed non-halting {source_task} source')
    for key in ['seed', 'model', 'data', 'conditions']:
        if config[key] != source_config[key]:
            raise ValueError(f'Diagnostic source config mismatch: {key}')
    for name in ['src/data/generator.py', 'src/data/solver.py', 'src/data/operators.py',
                 'src/data/encode.py', 'src/models/recurrent.py']:
        if record['source_files'].get(name) != hashlib.sha256((ROOT/name).read_bytes()).hexdigest():
            raise ValueError(f'Diagnostic source implementation mismatch: {name}')
    seed_all(config['seed'], config['training'].get('cpu_threads', 1))
    device = select_device(config['training']['device'])
    run.record.update(device=str(device), dtype='float32')
    dc = config['data']
    train = make_dataset(dc['train_examples'], dc['train_depths'], config['seed'], 'train')
    validation = make_dataset(dc['validation_examples'], dc['validation_depths'], config['seed'], 'validation')
    manifest = [rec['audit'] for pair in train+validation for rec in pair.values()]
    original = [json.loads(line) for line in (source/'manifest.jsonl').read_text().splitlines()]
    if manifest != original:
        raise ValueError('Regenerated manifest does not match source examples/labels exactly')
    return source, source_metrics, train, validation, device


def diagnose_solver(config, run, member):
    """Replay selected/final checkpoints on identical training and ID examples."""
    source, source_metrics, train, validation, device = replay_source(config, run, member, 'pilot')
    source_id, dc = config['diagnostic_source_run'], config['data']
    id_validation = [pair for pair in validation if pair['parallel']['audit']['depth'] in dc['train_depths']]
    run.metrics.update(stage='pilot', split='ID', diagnostic='selected_vs_final_checkpoint_replay',
                       source_run=source_id, manifest_replay_verified=True, optimizer_steps=0, conditions={})
    splits = {'training': train, 'validation_id': id_validation}
    tokens = {split: torch.tensor([encode(pair['parallel']['visible']) for pair in pairs], dtype=torch.int64, device=device)
              for split, pairs in splits.items()}
    for condition in config['conditions']:
        result = run.metrics['conditions'][condition] = {}
        for role, suffix, hash_key in [('selected', '', 'checkpoint_id'), ('final', '-last', 'last_checkpoint_id')]:
            checkpoint = source/'checkpoints'/f'{condition}{suffix}.pt'
            checkpoint_id = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if checkpoint_id != source_metrics['conditions'][condition][hash_key]:
                raise ValueError(f'{condition} {role} checkpoint hash mismatch')
            payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
            mc = config['model']
            model = RecurrentTransformer(mc['width'], mc['attention_heads'], mc['ffn_width'], mc['dropout']).to(device)
            model.load_state_dict(payload['model'])
            model.eval()
            info = dict(step=payload['steps'], checkpoint_id=checkpoint_id)
            for split, pairs in splits.items():
                targets = torch.tensor([pair[condition]['target'] for pair in pairs], dtype=torch.int64, device=device)
                depths = torch.tensor([pair[condition]['audit']['depth'] for pair in pairs])
                info[split] = forced_metrics(model, tokens[split], targets, depths, cap=16,
                                             batch_size=config['training']['batch_size'])
            result[role] = info
            run.save()
            print(f'{condition} {role} step={info["step"]}: train_cap8={info["training"]["accuracy_by_loop"][7]:.4f} '
                  f'ID_cap8={info["validation_id"]["accuracy_by_loop"][7]:.4f}', flush=True)
    run.record['interpretation'] = 'Selected/final checkpoint replay only; no optimizer updates. Compare training-pool fit with held-out ID performance before diagnosing overfitting or changing training.'
    run.record['follow_ups'] = 'Choose one controlled solver diagnostic using ID evidence; no halting training until reliable solver learning, and keep depths 7–12 sealed.'
    return run.metrics


@torch.no_grad()
def forced_metrics(model, tokens, targets, depths, cap=16, batch_size=32):
    if bool(((depths < 1) | (depths > 6)).any()):
        raise ValueError('OOD depths 7–12 remain sealed')
    if model.training:
        raise ValueError('Call eval() before forced evaluation')
    traces = torch.cat([model.rollout(batch, cap)[0].cpu() for batch in tokens.split(batch_size)])
    return forced_metrics_from_trace(traces, targets, depths)


def forced_metrics_from_trace(traces, targets, depths):
    """Summarize one saved answer trace without executing the model again."""
    if (traces.ndim != 3 or traces.shape[0] < 1 or traces.shape[1] < 1 or traces.shape[2] != 6
            or targets.ndim != 1 or depths.ndim != 1
            or len(targets) != len(traces) or len(depths) != len(traces)
            or not bool(torch.isfinite(traces).all())
            or bool(((targets < 0) | (targets > 5)).any())
            or bool(((depths < 1) | (depths > 6)).any())):
        raise ValueError('Expected finite [N,T,6] traces, aligned six-class targets and sealed-safe ID depths')
    traces = traces.detach().cpu()
    cap = traces.shape[1]
    targets, depths = targets.cpu(), depths.cpu()
    probabilities = traces.softmax(-1)
    correct = traces.argmax(-1) == targets[:, None]
    true_probability = probabilities.gather(2, targets[:, None, None].expand(-1, cap, 1)).squeeze(-1)
    true_logit = traces.gather(2, targets[:, None, None].expand(-1, cap, 1)).squeeze(-1)
    wrong_logits = traces.clone()
    wrong_logits.scatter_(2, targets[:, None, None].expand(-1, cap, 1), float('-inf'))
    margin = true_logit-wrong_logits.max(-1).values
    flipped = (correct.cumsum(1) > 0) & ~correct
    ever = correct.any(1)
    return dict(examples=len(traces), forced_trace_executed_steps=cap,
                accuracy_by_loop=correct.float().mean(0).tolist(),
                true_class_probability_by_loop=true_probability.mean(0).tolist(),
                logit_margin_by_loop=margin.mean(0).tolist(),
                accuracy_by_depth={str(int(k)): correct[depths == k].float().mean(0).tolist() for k in depths.unique()},
                peak_to_cap_drop=float(correct.float().mean(0).max()-correct[:, -1].float().mean()),
                ever_correct_then_wrong_fraction=float(flipped.any(1)[ever].float().mean()) if bool(ever.any()) else None,
                compute_note='Every forced trace executes cap layers; no expected/early-exit compute saving claimed')


def compare_policies(checkpoint, manifest, policies, caps=(8, 16)):
    raise NotImplementedError('Next gate: compare policies on one learned checkpoint, ID selection only')


def benchmark_latency(model, tokens, policy, cap, warmup=20, repeats=100):
    """Measure synchronized public inference-call latency for one preloaded batch."""
    if policy != 'fixed':
        raise ValueError('Only the fixed policy is implemented')
    if not isinstance(tokens, torch.Tensor) or tokens.dtype != torch.int64 or tokens.ndim != 2:
        raise ValueError('tokens must be an int64 [batch, 100] tensor')
    if tokens.shape[1] != 100 or len(tokens) < 1:
        raise ValueError('tokens must have shape [batch, 100] with a nonempty batch')
    if type(cap) is not int or cap < 1:
        raise ValueError('cap must be a positive integer')
    if type(warmup) is not int or warmup < 0:
        raise ValueError('warmup must be a nonnegative integer')
    if type(repeats) is not int or repeats < 1:
        raise ValueError('repeats must be a positive integer')
    if model.training:
        raise ValueError('Call eval() before latency measurement')

    device = tokens.device
    for _ in range(warmup):
        model.infer(tokens, policy, cap)
    synchronize(device)

    durations = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        model.infer(tokens, policy, cap)
        synchronize(device)
        durations.append(time.perf_counter() - start)

    mean_seconds = float(np.mean(durations))
    return {
        'batch_size': len(tokens),
        'cap': cap,
        'warmup_calls': warmup,
        'repeats': repeats,
        'latency_seconds_mean': mean_seconds,
        'latency_seconds_p50': float(np.quantile(durations, 0.50)),
        'latency_seconds_p95': float(np.quantile(durations, 0.95)),
        'latency_ms_mean': mean_seconds * 1000,
        'latency_ms_p50': float(np.quantile(durations, 0.50)) * 1000,
        'latency_ms_p95': float(np.quantile(durations, 0.95)) * 1000,
        'examples_per_second': len(tokens) / mean_seconds,
        'synchronization': 'torch.mps.synchronize before/after each timed call' if device.type == 'mps' else 'synchronous CPU',
    }
