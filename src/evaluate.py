"""ID-only fixed forced traces. Halting policy comparison follows next gate."""
import hashlib
import json
from pathlib import Path

import torch

from src.data.encode import encode
from src.data.generator import make_dataset
from src.models.recurrent import RecurrentTransformer
from src.runtime import ROOT, load_config, require_training_machine, require_smoke_limits, seed_all, select_device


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
    return dict(examples=len(tokens), forced_trace_executed_steps=cap,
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
    raise NotImplementedError('Next gate: M4 Pro only, synchronize and report batch-1 p50/p95')
