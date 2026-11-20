"""Fixed overfit, bounded smoke and evidence-gated solver/retrieval diagnostics."""
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F

from src.data.encode import encode
from src.data.generator import make_dataset
from src.models.recurrent import RecurrentTransformer
from src.runtime import ROOT, require_training_machine, require_smoke_limits, seed_all, select_device, synchronize, write_json


def validate_pilot(config, root=ROOT):
    """Require current successful evidence before the first real solver screen."""
    cfg = config['training']
    if config['stage'] != 'pilot' or config['data']['train_depths'] != [1, 2, 3, 4]:
        raise ValueError('First pilot must train depths 1–4')
    if (config['conditions'] != ['parallel', 'sequential'] or cfg['steps'] < 1
            or not 1 <= cfg.get('check_every', 0) <= cfg['steps'] or cfg.get('fixed_horizon') is not None
            or cfg['max_steps'] != 8 or config['data']['validation_depths'] != [1, 2, 3, 4, 5, 6]
            or config['data']['validation_examples'] < 6):
        raise ValueError('Pilot requires both core conditions, positive steps/check interval, sampled cap 8 and validation 1–6')
    return validate_prerequisites(config, root)


def validate_retrieval(config, root=ROOT):
    """Depth-one binding check; never substitutes for the composition pilot."""
    cfg, data = config['training'], config['data']
    if (config['stage'] not in ('retrieval', 'smoke') or config['conditions'] != ['parallel']
            or data['train_depths'] != [1] or data['validation_depths'] != [1]
            or data['train_examples'] < 1 or data['validation_examples'] < 1
            or cfg['steps'] < 1 or not 1 <= cfg.get('check_every', 0) <= cfg['steps']
            or cfg.get('fixed_horizon') is not None or cfg['max_steps'] != 8):
        raise ValueError('Retrieval requires depth 1 only, one parallel condition, positive sizes/steps/check interval and sampled cap 8')
    if config['stage'] == 'smoke':
        require_smoke_limits(config)
        return {}
    return validate_prerequisites(config, root)


def validate_arithmetic(config, root=ROOT):
    """Evidence-gated single-operator Z6 control using the pilot's fixed protocol."""
    cfg, data = config['training'], config['data']
    condition = config.get('conditions')
    if (config['stage'] != 'arithmetic' or condition not in (['add'], ['sub'])
            or data['train_depths'] != [1, 2, 3, 4]
            or data['validation_depths'] != [1, 2, 3, 4, 5, 6]
            or cfg['steps'] < 1 or not 1 <= cfg.get('check_every', 0) <= cfg['steps']
            or cfg.get('fixed_horizon') is not None or cfg['max_steps'] != 8):
        raise ValueError('Arithmetic control requires one add/sub operator, training depths 1–4, validation depths 1–6 and sampled cap 8')
    return validate_prerequisites(config, root)


def validate_prerequisites(config, root=ROOT):
    """Shared source/shape checks for real solver and retrieval training."""
    cfg = config['training']
    evidence = config.get('prerequisites', {})
    if set(evidence) != {'audit', 'overfit', 'mps_smoke', 'calibration'}:
        raise ValueError('Pilot requires audit, overfit, mps_smoke and calibration run IDs')
    data_sources = ['src/data/generator.py', 'src/data/operators.py', 'src/data/encode.py', 'src/data/solver.py']
    for name, run_id in evidence.items():
        if not isinstance(run_id, str) or Path(run_id).name != run_id or run_id in ('.', '..'):
            raise ValueError('Prerequisite must be a single run ID')
        folder = Path(root)/'runs'/run_id
        record = json.loads((folder/'run.json').read_text())
        metrics = json.loads((folder/'metrics.json').read_text())
        if record['status'] != 'ok':
            raise ValueError(f'{name} prerequisite did not succeed')
        sources = data_sources + ['src/audit.py'] if name == 'audit' else (['src/models/recurrent.py', 'scripts/calibrate.py'] if name == 'calibration'
                                                       else data_sources + ['src/models/recurrent.py'])
        for source in sources:
            if record['source_files'].get(source) != hashlib.sha256((ROOT/source).read_bytes()).hexdigest():
                raise ValueError(f'{name} prerequisite source mismatch: {source}')
        if name == 'audit':
            passed = metrics.get('gate', {}).get('passed') is True and metrics.get('label_and_invariance_gate') is True
        elif name == 'calibration':
            prior_config = yaml.safe_load((folder/'config.yaml').read_text())
            passed = (metrics.get('measured_steps') == 500 and metrics.get('cap') == cfg['max_steps']
                      and metrics.get('batch_size') == cfg['batch_size'] and prior_config['model'] == config['model']
                      and prior_config['training']['dtype'] == cfg['dtype']
                      and record['device'] == cfg['device'])
        else:
            conditions = metrics.get('conditions', {})
            passed = metrics.get('gate_passed') is True and set(conditions) == {'parallel', 'sequential'}
            if name == 'mps_smoke':
                passed = passed and record['device'] == 'mps' and metrics.get('diagnostic') == 'smoke'
            else:
                prior_config = yaml.safe_load((folder/'config.yaml').read_text())
                passed = (passed and metrics.get('diagnostic') == 'overfit'
                          and prior_config['data']['train_examples'] == 64
                          and all(c.get('overfit_gate_passed') is True and c.get('train_accuracy') == 1.
                                  for c in conditions.values()))
        if not passed:
            raise ValueError(f'{name} prerequisite gate or calibration shape/backend failed')
    return evidence


def train_steps(model, tokens, targets, steps, batch_size, learning_rate, cap=8, fixed_horizon=None,
                seed=566, weight_decay=.01, gradient_clip_norm=1.0, check_every=None, callback=None,
                validation=None, batch_transform=None):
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
        batch = tokens[index]
        if batch_transform is not None:
            batch = batch_transform(batch, step)
        logits, _ = model.rollout(batch, horizon)
        loss = F.cross_entropy(logits[:, -1], targets[index])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite answer loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach())); horizons.append(horizon)
        if check_every and (step % check_every == 0 or step == steps):
            model.eval()
            check_tokens, check_targets = validation if validation is not None else (tokens, targets)
            if len(check_tokens) < 1 or len(check_tokens) != len(check_targets):
                raise ValueError('Validation needs nonempty aligned tokens and targets')
            with torch.no_grad():
                logits = torch.cat([model.rollout(batch, fixed_horizon or cap)[0][:, -1]
                                    for batch in check_tokens.split(batch_size)])
                accuracy = float((logits.argmax(-1) == check_targets).float().mean())
                check_loss = float(F.cross_entropy(logits, check_targets))
            check = dict(step=step, loss=losses[-1])
            if validation is None:
                check['train_accuracy'] = accuracy
            else:
                check.update(validation_accuracy=accuracy, validation_loss=check_loss,
                             validation_examples=len(check_tokens))
            checks.append(check)
            message = f'train step={step} {"validation" if validation is not None else "train"}_accuracy={accuracy:.4f} minibatch_loss={losses[-1]:.5f}'
            if validation is not None:
                message += f' validation_loss={check_loss:.5f}'
            print(message, flush=True)
            if callback:
                callback(checks[-1])
            model.train()
            if validation is None and accuracy == 1:
                break
    synchronize(tokens.device)
    return dict(steps=len(losses), loss_history=losses, horizon_history=horizons, checks=checks,
                training_seconds=time.perf_counter()-start, optimizer=optimizer,
                index_rng_state=index_rng.get_state(), horizon_rng_state=horizon_rng.getstate())


def run_training(config, run, member, task='smoke'):
    if task not in ('smoke', 'overfit', 'pilot', 'retrieval', 'arithmetic'):
        raise ValueError('Supported training tasks: smoke, overfit, pilot, retrieval, arithmetic')
    retrieval = task == 'retrieval'
    arithmetic = task == 'arithmetic'
    pilot = task in ('pilot', 'retrieval', 'arithmetic')
    if task == 'overfit' or (pilot and config['stage'] != 'smoke'):
        require_training_machine(member)
        if pilot:
            (validate_retrieval if retrieval else (validate_arithmetic if arithmetic else validate_pilot))(config, run.root)
    else:
        require_smoke_limits(config)
        if retrieval:
            validate_retrieval(config, run.root)
    cfg, data_cfg = config['training'], config['data']
    seed_all(config['seed'], cfg.get('cpu_threads', 1))
    device = select_device(cfg['device'])
    run.record.update(device=str(device), dtype='float32')
    train = make_dataset(data_cfg['train_examples'], data_cfg['train_depths'], config['seed'], 'train')
    validation = make_dataset(data_cfg['validation_examples'], data_cfg['validation_depths'], config['seed'], 'validation')
    if retrieval:
        for pair in train+validation:
            visible = pair['parallel']['visible']
            query = visible['query']
            labels = [relation for source, relation, target in visible['edges']
                      if source == query['source'] and target == query['target']]
            if len(labels) != 1 or any(rec['target'] != labels[0] for rec in pair.values()):
                raise ValueError('Depth-one targets must equal the visible query-edge relation in every table')
    with (run.path/'manifest.jsonl').open('w') as f:
        for pair in train+validation:
            for rec in pair.values():
                f.write(json.dumps(rec['audit'], sort_keys=True)+'\n')
    tokens = torch.tensor([encode(p['parallel']['visible']) for p in train], dtype=torch.int64, device=device)
    val_tokens = torch.tensor([encode(p['parallel']['visible']) for p in validation], dtype=torch.int64, device=device)
    depths = torch.tensor([p['parallel']['audit']['depth'] for p in validation])
    id_mask = torch.tensor([int(k) in data_cfg['train_depths'] for k in depths])
    id_index = id_mask.nonzero(as_tuple=True)[0].to(device)
    proxy_index = (~id_mask).nonzero(as_tuple=True)[0].to(device)
    run.metrics.update(stage='retrieval' if retrieval else ('arithmetic' if arithmetic else 'pilot'), split='ID', diagnostic=task, conditions={})
    if retrieval:
        run.metrics['target_check'] = 'All four targets equal the visible direct-edge relation; no composition required'
    if pilot:
        run.metrics['prerequisites'] = config.get('prerequisites', 'bounded CPU smoke only')
    checkpoint_dir = run.path/'checkpoints'; checkpoint_dir.mkdir(exist_ok=True)
    passed = True
    for condition in config['conditions']:
        seed_all(config['seed'], cfg.get('cpu_threads', 1))
        model_cfg = config['model']
        model = RecurrentTransformer(width=model_cfg['width'], attention_heads=model_cfg['attention_heads'],
                                     ffn_width=model_cfg['ffn_width'], dropout=model_cfg['dropout']).to(device)
        targets = torch.tensor([p[condition]['target'] for p in train], device=device)
        val_targets = torch.tensor([p[condition]['target'] for p in validation], device=device)
        run.metrics['conditions'][condition] = {'progress': []}
        checkpoint = checkpoint_dir/f'{condition}.pt'
        best_loss = float('inf')
        def log_progress(check):
            nonlocal best_loss
            run.metrics['conditions'][condition]['progress'].append(check)
            if pilot and check['validation_loss'] < best_loss:
                best_loss = check['validation_loss']
                torch.save(dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                                config=config, condition=condition, seed=config['seed'], steps=check['step'],
                                source_hash=run.record['source_hash'], selection_depths=data_cfg['train_depths'],
                                checkpoint_role='ID-selected model for evaluation/warm-start; no optimizer state'), checkpoint)
            run.save()
        result = train_steps(model, tokens, targets, steps=cfg['steps'], batch_size=cfg['batch_size'],
                             learning_rate=cfg['learning_rate'], cap=cfg['max_steps'], fixed_horizon=cfg.get('fixed_horizon'),
                             seed=config['seed'], weight_decay=cfg['weight_decay'], gradient_clip_norm=cfg['gradient_clip_norm'],
                             check_every=cfg.get('check_every', cfg['steps']) if pilot else config.get('overfit', {}).get('check_every'),
                             callback=log_progress,
                             validation=(val_tokens.index_select(0, id_index), val_targets.index_select(0, id_index)) if pilot else None)
        final_checkpoint = checkpoint_dir/f'{condition}-last.pt' if pilot else checkpoint
        torch.save(dict(model=model.state_dict(), optimizer=result['optimizer'].state_dict(), config=config,
                        condition=condition, seed=config['seed'], torch_rng=torch.get_rng_state(),
                        index_rng=result['index_rng_state'], horizon_rng=result['horizon_rng_state'],
                        steps=result['steps'], source_hash=run.record['source_hash']), final_checkpoint)
        from src.evaluate import forced_metrics
        if retrieval:
            model.eval()
            final_train = forced_metrics(model, tokens, targets, torch.ones(len(tokens), dtype=torch.int64),
                                         cap=cfg['max_steps'], batch_size=cfg['batch_size'])
        if pilot:
            selected = torch.load(checkpoint, map_location='cpu', weights_only=True)
            model.load_state_dict(selected['model'])
        model.eval()
        val_metrics = forced_metrics(model, val_tokens.index_select(0, id_index) if pilot else val_tokens,
                                     val_targets.index_select(0, id_index) if pilot else val_targets,
                                     depths[id_mask] if pilot else depths, cap=16, batch_size=cfg['batch_size'])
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
        if pilot:
            info.update(progress=result['checks'], validation_id=val_metrics,
                        selected_checkpoint_train_accuracy=accuracy,
                        final_minibatch_loss=result['loss_history'][-1],
                        validation_pseudo_ood=forced_metrics(model, val_tokens.index_select(0, proxy_index), val_targets.index_select(0, proxy_index),
                            depths[~id_mask], cap=16, batch_size=cfg['batch_size']) if bool((~id_mask).any()) else None,
                        selection=dict(metric='cap8_ID_validation_cross_entropy', depths=data_cfg['train_depths'],
                                       best_step=selected['steps'], best_loss=best_loss),
                        last_checkpoint_id=hashlib.sha256(final_checkpoint.read_bytes()).hexdigest(),
                        convergence_established=False)
        if retrieval:
            counts = torch.bincount(targets.cpu(), minlength=6)
            constant = int(counts.argmax())
            info.update(final_checkpoint_train_accuracy=final_train['accuracy_by_loop'][-1],
                        final_checkpoint_validation_accuracy=result['checks'][-1]['validation_accuracy'],
                        constant_baseline={'selection': 'global training-answer counts; smallest class on ties',
                                           'class': constant, 'training_counts': counts.tolist(),
                                           'id_accuracy': float((val_targets == constant).float().mean())})
        info['checkpoint_id'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        trace_dir = run.path/'traces'; trace_dir.mkdir(exist_ok=True)
        write_json(trace_dir/f'{condition}-training.json', dict(loss=result['loss_history'], horizon=result['horizon_history']))
        if pilot:
            with torch.no_grad():
                traces = [tuple(x.cpu() for x in model.rollout(batch, 16)) for batch in val_tokens.split(cfg['batch_size'])]
            torch.save(dict(logits=torch.cat([x[0] for x in traces]),
                            raw_halt_logits=torch.cat([x[1] for x in traces]), targets=val_targets.cpu(),
                            tokens=val_tokens.cpu(), depths=depths,
                            example_ids=[p[condition]['audit']['example_id'] for p in validation],
                            checkpoint_id=info['checkpoint_id'], condition=condition), trace_dir/f'{condition}-validation.pt')
        run.metrics['conditions'][condition] = info
        run.save()
        label = f'selected_step={selected["steps"]} selected_train_accuracy' if pilot else 'train_accuracy'
        print(f'{condition}: {label}={accuracy:.4f} steps={result["steps"]} parameters={info["unique_parameters"]}', flush=True)
        if retrieval:
            print(f'retrieval final step={result["steps"]}: train_cap8={info["final_checkpoint_train_accuracy"]:.4f} '
                  f'ID_cap8={info["final_checkpoint_validation_accuracy"]:.4f} '
                  f'constant_ID={info["constant_baseline"]["id_accuracy"]:.4f}', flush=True)
    run.metrics['execution_passed' if pilot else 'gate_passed'] = passed
    run.record['interpretation'] = ('Tiny memorization diagnostic only; it does not demonstrate ID generalization or structure-sensitive compute.'
                                    if task == 'overfit' else ('Bounded non-halting screen; checkpoint selected by cap-8 ID validation CE only. No convergence guarantee.'
                                    if pilot else 'Short end-to-end smoke only; accuracy is not a scientific result.'))
    if arithmetic:
        run.record['interpretation'] = 'Single Z6 arithmetic control; selected by cap-8 ID validation CE. No adaptive compute or decoy compute difference is measured.'
    if pilot and config['stage'] == 'smoke':
        run.record['interpretation'] = 'Bounded pilot-path integration smoke only; checkpoint/trace plumbing, not evidence of solver learning.'
    run.record['follow_ups'] = ('Review ID learning curves and separate pseudo-OOD traces before declaring convergence or warm-starting halting.'
                               if pilot else 'Leakage gate must pass before serious solver training. Calibrate before setting any full run budget.')
    if retrieval:
        run.record['interpretation'] = 'Depth-one relation retrieval only; cannot establish composition learning or clear the composition solver gate.'
        run.record['follow_ups'] = 'Compare selected/final training and held-out ID accuracy with the training-selected constant baseline before choosing another diagnostic.'
    if arithmetic:
        run.record['follow_ups'] = 'Compare paired add/sub selected-checkpoint ID learning with scripts/analyze_decoy.py; adaptive compute requires a later same-checkpoint policy evaluation.'
    if not passed:
        raise RuntimeError('64-example overfit gate failed; inspect checks and forced loops')
    return run.metrics


def warm_start(checkpoint, stage, config):
    """Stage A freezes backbone; optional stage B uses 0.1x LR. Next milestone."""
    raise NotImplementedError('Requires converged solver and full forced-loop benchmark first')
