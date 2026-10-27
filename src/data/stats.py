"""Descriptive statistics for generated ID datasets. Depths 7–12 stay sealed."""
import argparse
from collections import Counter
import shlex
import sys

from src.data.generator import VERSION, make_dataset
from src.runtime import Run, load_config


def _shape(visible):
    indeg, outdeg = [0]*24, [0]*24
    for a, _, b in visible['edges']:
        indeg[b] += 1; outdeg[a] += 1
    q = visible['query']
    return ((tuple(sorted(indeg)), tuple(sorted(outdeg)), tuple(sorted(i+o for i, o in zip(indeg, outdeg)))),
            (indeg[q['source']], outdeg[q['source']], indeg[q['target']], outdeg[q['target']]))


def dataset_statistics(pairs):
    if not pairs:
        raise ValueError('Need at least one generated pair')
    records = [p['parallel'] for p in pairs]
    depths = sorted({r['audit']['depth'] for r in records})
    by_depth = Counter(r['audit']['depth'] for r in records)
    groups = Counter(r['audit']['group_id'] for r in records)
    shapes = {_shape(r['visible']) for r in records}
    answers = {}
    for name in pairs[0]:
        overall = Counter(p[name]['target'] for p in pairs)
        per_depth = {k: Counter(p[name]['target'] for p in pairs if p[name]['audit']['depth'] == k) for k in depths}
        answers[name] = dict(
            overall={str(a): overall[a] for a in range(6)},
            majority_rate=max(overall.values())/len(pairs),
            by_depth={str(k): {str(a): c[a] for a in range(6)} for k, c in per_depth.items()},
            majority_rate_by_depth={str(k): max(c.values())/by_depth[k] for k, c in per_depth.items()})
    labels = Counter(r for rec in records for _, r, _ in rec['visible']['edges'])
    path_labels = Counter(rec['visible']['edges'][i][1] for rec in records for i in rec['audit']['path_edge_ids'])
    attempts = {k: [r['audit']['attempts'] for r in records if r['audit']['depth'] == k] for k in depths}
    rejections = Counter()
    for r in records:
        rejections.update(r['audit']['rejections'])
    return dict(
        generator_version=VERSION, examples=len(pairs), splits=sorted({r['audit']['split'] for r in records}),
        examples_by_depth={str(k): by_depth[k] for k in depths},
        distinct_group_ids=len(groups), max_examples_per_group=max(groups.values()),
        identical_degree_signature=len({s[0] for s in shapes}) == 1,
        query_degrees=sorted({s[1] for s in shapes}),
        answers=answers,
        edge_label_counts={str(a): labels[a] for a in range(6)},
        path_label_counts={str(a): path_labels[a] for a in range(6)},
        attempts_by_depth={str(k): dict(mean=sum(v)/len(v), min=min(v), max=max(v)) for k, v in attempts.items()},
        acceptance_rate=len(records)/sum(sum(v) for v in attempts.values()),
        rejections=dict(rejections))


def run_statistics(config, run):
    run.record.update(device='cpu', dtype='n/a (no model)', stage='data_statistics')
    data = config['data']
    # Same calls as src/train.py. Sampled puzzles can differ across Python/NetworkX environments (notes/data.md),
    # so this matches the pilot's data exactly only in the pilot's environment.
    datasets = dict(train=make_dataset(data['train_examples'], data['train_depths'], config['seed'], 'train'),
                    validation=make_dataset(data['validation_examples'], data['validation_depths'], config['seed'], 'validation'))
    train_groups = {p['parallel']['audit']['group_id'] for p in datasets['train']}
    validation_groups = {p['parallel']['audit']['group_id'] for p in datasets['validation']}
    run.metrics.update(stage='data_statistics', split='ID', chance=1/6,
                       group_overlap_train_validation=len(train_groups & validation_groups),
                       datasets={split: dataset_statistics(pairs) for split, pairs in datasets.items()})
    run.record['interpretation'] = 'Descriptive dataset statistics only; no model, no gate, no OOD depths.'
    run.record['follow_ups'] = ('Uniform-random chance is 1/6; majority_rate_by_depth is a descriptive, post-hoc label share. '
                              'Choose any predictive constant-class baseline on training data before evaluating held-out ID examples.')
    run.save()
    return run.metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/pilot.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    with Run(cfg, 'dataset statistics', args.member, shlex.join([sys.executable, '-m', 'src.data.stats', *sys.argv[1:]]),
             config_path=args.config, member=args.member) as run:
        run_statistics(cfg, run)
