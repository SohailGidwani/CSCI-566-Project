"""Fixed tiny overfit and sampled-horizon smoke; serious training is gated."""
import hashlib
import json
import random
import time

import torch
from torch.nn import functional as F

from src.data.encode import encode
from src.data.generator import make_dataset
from src.models.recurrent import RecurrentTransformer
from src.runtime import require_training_machine, require_smoke_limits, seed_all, select_device, synchronize, write_json


def train_steps(model, tokens, targets, steps, batch_size, learning_rate, cap=8, fixed_horizon=None,
                seed=566, weight_decay=.01, gradient_clip_norm=1.0, check_every=None, callback=None):
    if steps < 1 or cap < 1 or (fixed_horizon is not None and not 1 <= fixed_horizon <= cap):
        raise ValueError('Invalid step count or horizon')
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    index_rng = torch.Generator().manual_seed(seed)
    horizon_rng = random.Random(seed)
    losses, horizons, checks = [], [], []
    model.train()
    start = time.perf_counter()
    for step in range(1, steps+1):
        index = torch.randperm(len(tokens), generator=index_rng)[:batch_size].to(tokens.device)
        horizon = fixed_horizon if fixed_horizon is not None else horizon_rng.randint(1, cap)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model.rollout(tokens[index], horizon)
        loss = F.cross_entropy(logits[:, -1], targets[index])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite answer loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach())); horizons.append(horizon)
        if check_every and (step % check_every == 0 or step == steps):
            model.eval()
            with torch.no_grad():
                predictions = torch.cat([model.rollout(batch, fixed_horizon or cap)[0][:, -1].argmax(-1)
                                         for batch in tokens.split(batch_size)])
                accuracy = float((predictions == targets).float().mean())
            checks.append(dict(step=step, train_accuracy=accuracy, loss=losses[-1]))
            print(f'train step={step} accuracy={accuracy:.4f} loss={losses[-1]:.5f}', flush=True)
            if callback:
                callback(checks[-1])
            model.train()
            if accuracy == 1:
                break
    synchronize(tokens.device)
    return dict(steps=len(losses), loss_history=losses, horizon_history=horizons, checks=checks,
                training_seconds=time.perf_counter()-start, optimizer=optimizer,
                index_rng_state=index_rng.get_state(), horizon_rng_state=horizon_rng.getstate())


def run_training(config, run, member, task='smoke'):
    if task not in ('smoke', 'overfit'):
        raise ValueError('Only smoke and tiny overfit are implemented; serious training awaits leakage gate')
    if task == 'overfit':
        require_training_machine(member)
    else:
        require_smoke_limits(config)
    cfg, data_cfg = config['training'], config['data']
    seed_all(config['seed'], cfg.get('cpu_threads', 1))
    device = select_device(cfg['device'])
    run.record.update(device=str(device), dtype='float32')
    train = make_dataset(data_cfg['train_examples'], data_cfg['train_depths'], config['seed'], 'train')
    validation = make_dataset(data_cfg['validation_examples'], data_cfg['validation_depths'], config['seed'], 'validation')
    with (run.path/'manifest.jsonl').open('w') as f:
        for pair in train+validation:
            for rec in pair.values():
                f.write(json.dumps(rec['audit'], sort_keys=True)+'\n')
    tokens = torch.tensor([encode(p['parallel']['visible']) for p in train], dtype=torch.int64, device=device)
    val_tokens = torch.tensor([encode(p['parallel']['visible']) for p in validation], dtype=torch.int64, device=device)
    depths = torch.tensor([p['parallel']['audit']['depth'] for p in validation])
    run.metrics.update(stage='pilot', split='ID', diagnostic=task, conditions={})
    passed = True
    for condition in config['conditions']:
        seed_all(config['seed'], cfg.get('cpu_threads', 1))
        model_cfg = config['model']
        model = RecurrentTransformer(width=model_cfg['width'], attention_heads=model_cfg['attention_heads'],
                                     ffn_width=model_cfg['ffn_width'], dropout=model_cfg['dropout']).to(device)
        targets = torch.tensor([p[condition]['target'] for p in train], device=device)
        val_targets = torch.tensor([p[condition]['target'] for p in validation], device=device)
        run.metrics['conditions'][condition] = {'progress': []}
        def log_progress(check):
            run.metrics['conditions'][condition]['progress'].append(check)
            run.save()
        result = train_steps(model, tokens, targets, steps=cfg['steps'], batch_size=cfg['batch_size'],
                             learning_rate=cfg['learning_rate'], cap=cfg['max_steps'], fixed_horizon=cfg.get('fixed_horizon'),
                             seed=config['seed'], weight_decay=cfg['weight_decay'], gradient_clip_norm=cfg['gradient_clip_norm'],
                             check_every=config.get('overfit', {}).get('check_every'), callback=log_progress)
        model.eval()
        from src.evaluate import forced_metrics
        val_metrics = forced_metrics(model, val_tokens, val_targets, depths, cap=16, batch_size=cfg['batch_size'])
        train_metrics = forced_metrics(model, tokens, targets, torch.tensor([p['parallel']['audit']['depth'] for p in train]),
                                       cap=cfg.get('fixed_horizon', cfg['max_steps']), batch_size=cfg['batch_size'])
        accuracy = train_metrics['accuracy_by_loop'][-1]
        info = dict(steps=result['steps'], unique_parameters=sum(p.numel() for p in model.parameters()),
                    train_accuracy=accuracy, final_loss=result['loss_history'][-1], initial_loss=result['loss_history'][0],
                    training_seconds=result['training_seconds'], validation=val_metrics,
                    training_accuracy_by_loop=train_metrics['accuracy_by_loop'], checks=result['checks'],
                    training_horizon='fixed' if cfg.get('fixed_horizon') else 'uniform per batch 1..8, independent of depth')
        if task == 'overfit':
            info['overfit_gate_passed'] = accuracy >= config['overfit']['required_accuracy']
            passed &= info['overfit_gate_passed']
        checkpoint_dir = run.path/'checkpoints'; checkpoint_dir.mkdir(exist_ok=True)
        checkpoint = checkpoint_dir/f'{condition}.pt'
        torch.save(dict(model=model.state_dict(), optimizer=result['optimizer'].state_dict(), config=config,
                        condition=condition, seed=config['seed'], torch_rng=torch.get_rng_state(),
                        index_rng=result['index_rng_state'], horizon_rng=result['horizon_rng_state'],
                        steps=result['steps'], source_hash=run.record['source_hash']), checkpoint)
        info['checkpoint_id'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        trace_dir = run.path/'traces'; trace_dir.mkdir(exist_ok=True)
        write_json(trace_dir/f'{condition}-training.json', dict(loss=result['loss_history'], horizon=result['horizon_history']))
        run.metrics['conditions'][condition] = info
        run.save()
        print(f'{condition}: train_accuracy={accuracy:.4f} steps={result["steps"]} parameters={info["unique_parameters"]}', flush=True)
    run.metrics['gate_passed'] = passed
    run.record['interpretation'] = ('Tiny memorization diagnostic only; it does not demonstrate ID generalization or structure-sensitive compute.'
                                    if task == 'overfit' else 'Short end-to-end smoke only; accuracy is not a scientific result.')
    run.record['follow_ups'] = 'Leakage gate must pass before serious solver training. Calibrate before setting any full run budget.'
    if not passed:
        raise RuntimeError('64-example overfit gate failed; inspect checks and forced loops')
    return run.metrics


def warm_start(checkpoint, stage, config):
    """Stage A freezes backbone; optional stage B uses 0.1x LR. Next milestone."""
    raise NotImplementedError('Requires converged solver and full forced-loop benchmark first')
