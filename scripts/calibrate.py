"""Warm-up then synchronized training timings; no generalization claim."""
import argparse
import shlex
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from src.data.encode import encode
from src.data.generator import generate
from src.models.recurrent import RecurrentTransformer
from src.runtime import Run, load_config, require_training_machine, require_smoke_limits, seed_all, select_device, synchronize


def calibrate(config, run, member):
    cfg = config['training']
    if config['stage'] != 'smoke':
        require_training_machine(member)
        if cfg['steps'] != 500:
            raise ValueError('Budget calibration requires exactly 500 measured steps')
    else:
        require_smoke_limits(config)
    seed_all(config['seed'], cfg.get('cpu_threads', 1))
    device = select_device(cfg['device'])
    mc = config['model']
    model = RecurrentTransformer(mc['width'], mc['attention_heads'], mc['ffn_width'], mc['dropout']).to(device)
    batch = [generate(config['data']['train_depths'][i % len(config['data']['train_depths'])], config['seed']+i, 'train')['parallel']
             for i in range(cfg['batch_size'])]
    tokens = torch.tensor([encode(r['visible']) for r in batch], dtype=torch.int64, device=device)
    targets = torch.tensor([r['target'] for r in batch], dtype=torch.int64, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    warmup = cfg.get('warmup_steps', 2)
    cap = cfg.get('fixed_horizon', cfg['max_steps'])
    durations = []
    run.record.update(device=str(device), dtype='float32', cpu_threads_actual=torch.get_num_threads())
    run.metrics.update(stage='pilot', split='ID', calibration_only=True,
                       measured_steps=0, warmup_steps=warmup, width=mc['width'], batch_size=len(tokens),
                       cap=cap, unique_parameters=sum(p.numel() for p in model.parameters()),
                       batch_policy='one repeated preloaded paired-data batch; allocator and data generation excluded from per-step timing',
                       optimizer='AdamW', peak_accelerator_memory_mb=None)
    for i in range(warmup+cfg['steps']):
        synchronize(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model.rollout(tokens, cap)
        loss = F.cross_entropy(logits[:, -1], targets)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite calibration loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip_norm'], error_if_nonfinite=True)
        optimizer.step()
        synchronize(device)
        if i >= warmup:
            durations.append(time.perf_counter()-start)
        if durations and len(durations) % 50 == 0:
            run.metrics.update(measured_steps=len(durations), seconds_per_step=float(np.mean(durations)))
            run.save()
            print(f'calibrate {len(durations)}/{cfg["steps"]}: {np.mean(durations):.5f} seconds/step [{device}]', flush=True)
    run.metrics.update(measured_steps=len(durations), seconds_per_step=float(np.mean(durations)),
                       step_seconds_p50=float(np.quantile(durations, .5)), step_seconds_p95=float(np.quantile(durations, .95)),
                       measured_wall_seconds=float(sum(durations)), examples_per_second=len(tokens)/float(np.mean(durations)),
                       executed_block_evaluations_per_measured_step=cap*len(tokens), final_loss=float(loss.detach()),
                       timing_synchronization='torch.mps.synchronize before/after each step' if device.type == 'mps' else 'synchronous CPU',
                       memory_note='Process peak RSS in run.json; per-device peak unavailable. No MPS memory claim.')
    run.record['interpretation'] = f'Measured {len(durations)} fixed-cap FP32 training steps on {device}. Repeated-batch timing only; not validation accuracy or MPS throughput when CPU fallback is used.'
    run.record['follow_ups'] = 'Use measured seconds/step only for this hardware/backend/shape. Serious run duration awaits leakage repair and learning curves.'
    return run.metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/smoke.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    with Run(config, 'synchronized training throughput calibration', args.member,
             shlex.join([sys.executable, '-m', 'scripts.calibrate', *sys.argv[1:]]), config_path=args.config, member=args.member) as run:
        calibrate(config, run, args.member)
