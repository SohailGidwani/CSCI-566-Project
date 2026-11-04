"""Synchronized batch-1 latency and batched-throughput benchmark."""
import argparse
import shlex
import sys

import torch

from src.data.encode import encode
from src.data.generator import generate
from src.evaluate import benchmark_latency
from src.models.recurrent import RecurrentTransformer
from src.runtime import (Run, load_config, require_training_machine,
                         require_smoke_limits, seed_all, select_device)


def run_latency(config, run, member):
    """Run the configured hardware benchmark; smoke settings are strictly bounded."""
    settings = config.get('latency')
    if not isinstance(settings, dict):
        raise ValueError('Config needs a latency section')
    caps, batch_sizes = settings.get('caps'), settings.get('batch_sizes')
    warmup, repeats = settings.get('warmup_steps'), settings.get('repeats')
    if (not isinstance(caps, list) or not caps or any(type(x) is not int or x < 1 for x in caps)
            or len(set(caps)) != len(caps)):
        raise ValueError('latency.caps must be unique positive integers')
    if (not isinstance(batch_sizes, list) or not batch_sizes
            or any(type(x) is not int or x < 1 for x in batch_sizes)
            or len(set(batch_sizes)) != len(batch_sizes)):
        raise ValueError('latency.batch_sizes must be unique positive integers')
    if type(warmup) is not int or warmup < 0 or type(repeats) is not int or repeats < 1:
        raise ValueError('latency warmup_steps/repeats must be valid integers')

    if config['stage'] == 'smoke':
        require_smoke_limits(config)
        if max(caps) > 8 or max(batch_sizes) > 4 or warmup > 2 or repeats > 5:
            raise ValueError('Smoke latency limits: cap<=8, batch<=4, warmup<=2, repeats<=5')
    else:
        require_training_machine(member)
        if config['training']['device'] != 'mps':
            raise ValueError('Real latency benchmark requires explicit MPS; CPU fallback is not a hardware result')
        if warmup < 20 or repeats < 100:
            raise ValueError('Real latency benchmark requires at least 20 warmups and 100 measured calls')

    seed_all(config['seed'], config['training'].get('cpu_threads', 1))
    device = select_device(config['training']['device'])
    model_config = config['model']
    model = RecurrentTransformer(model_config['width'], model_config['attention_heads'],
                                 model_config['ffn_width'], model_config['dropout']).to(device)
    model.eval()

    max_batch = max(batch_sizes)
    depth = config['data']['train_depths'][0]
    records = [generate(depth, config['seed'] + index, 'train')['parallel']
               for index in range(max_batch)]
    tokens = torch.tensor([encode(row['visible']) for row in records], dtype=torch.int64, device=device)

    run.record.update(device=str(device), dtype=config['training']['dtype'])
    run.metrics.update(stage='pilot', split='ID', diagnostic='inference_latency', optimizer_steps=0,
                       weight_initialization='seeded random initialization; architecture timing only',
                       measured_model_shape={'width': model_config['width'],
                                             'attention_heads': model_config['attention_heads'],
                                             'ffn_width': model_config['ffn_width']},
                       caps=caps, batch_sizes=batch_sizes, warmup_steps=warmup,
                       repeats=repeats, measurements={})
    for cap in caps:
        for batch_size in batch_sizes:
            key = f'cap_{cap}_batch_{batch_size}'
            result = benchmark_latency(model, tokens[:batch_size], 'fixed', cap, warmup, repeats)
            run.metrics['measurements'][key] = result
            run.save()
            print(f'latency cap={cap} batch={batch_size}: p50={result["latency_ms_p50"]:.3f} ms '
                  f'p95={result["latency_ms_p95"]:.3f} ms '
                  f'throughput={result["examples_per_second"]:.2f} examples/s [{device}]', flush=True)

    run.record['interpretation'] = ('Synchronized fixed-policy inference timing on a seeded random initialization. '
                                    'It measures architecture/hardware latency, not a trained checkpoint or model quality.')
    run.record['follow_ups'] = ('Compare only across recorded hardware, software, shape, cap and batch settings. '
                                'Peak accelerator memory is not measured; keep depths 7–12 sealed.')
    return run.metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/latency_smoke.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    with Run(config, 'synchronized inference latency benchmark', args.member,
             shlex.join([sys.executable, '-m', 'scripts.latency', *sys.argv[1:]]),
             config_path=args.config, member=args.member) as run:
        run_latency(config, run, args.member)
