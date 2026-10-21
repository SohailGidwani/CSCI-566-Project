"""Descriptive feature ablation for a failed audit; never clears the gate."""
import argparse
import shlex
import sys

import numpy as np

from src.audit import _classifier, input_features
from src.data.generator import make_dataset
from src.runtime import Run, load_config


def diagnose(config, run):
    n = config['audit']['examples_per_split']
    train = [p['parallel'] for p in make_dataset(n, range(1, 7), config['seed'], 'train')]
    test = [p['parallel'] for p in make_dataset(n, range(1, 7), config['seed'], 'validation')]
    assert not {r['audit']['group_id'] for r in train} & {r['audit']['group_id'] for r in test}
    x = np.stack([input_features(r['visible']) for r in train])
    z = np.stack([input_features(r['visible']) for r in test])
    y = np.array([r['audit']['depth'] for r in train]); truth = np.array([r['audit']['depth'] for r in test])
    assert x.shape[1] == z.shape[1] == 180
    result = dict(stage='pilot', split='ID', diagnostic_only=True, ablations={})
    for name, index in [('token_counts_unique_ids', slice(0,33)), ('global_degrees', slice(33,144)),
                        ('query_degrees', slice(144,148)), ('positions', slice(148,180))]:
        result['ablations'][name] = {}
        for model in ['logistic', 'forest']:
            prediction = _classifier(model, config['seed']).fit(x[:, index], y).predict(z[:, index])
            result['ablations'][name][model] = float((prediction == truth).mean())
    result['query_degree_means_by_depth'] = {str(k): z[truth == k, 144:148].mean(0).tolist() for k in range(1,7)}
    result['query_degree_order'] = ['source_in', 'source_out', 'target_in', 'target_out']
    run.metrics.update(result)
    run.record.update(device='cpu', dtype='float64', interpretation='Descriptive localization of depth leakage; no new significance claim or generator gate.',
                      follow_ups='Match query-neighborhood statistics across depths while preserving topology diversity and unique paths; version and rerun full audit before serious training.')
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/audit.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    with Run(cfg, 'localize failed nuisance depth audit', args.member,
             shlex.join([sys.executable, '-m', 'scripts.diagnose_audit', *sys.argv[1:]]), config_path=args.config, member=args.member) as run:
        diagnose(cfg, run)
