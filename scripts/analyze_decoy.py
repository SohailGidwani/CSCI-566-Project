"""Compare paired Z6 add/sub arithmetic pilot runs without inventing compute results."""
import argparse
import json
from pathlib import Path

import yaml

PAIRED_SOURCE_FILES = (
    'src/data/generator.py', 'src/data/operators.py', 'src/data/solver.py', 'src/data/encode.py',
    'src/models/recurrent.py', 'src/train.py', 'src/evaluate.py', 'src/runtime.py', 'scripts/run_queue.py',
)


def _load(run_dir, operator):
    run_dir = Path(run_dir)
    record = json.loads((run_dir/'run.json').read_text())
    metrics = json.loads((run_dir/'metrics.json').read_text())
    config = yaml.safe_load((run_dir/'config.yaml').read_text())
    if record.get('status') != 'ok' or metrics.get('execution_passed') is not True:
        raise ValueError(f'{run_dir}: run must have status=ok and execution_passed=true')
    if config.get('stage') != 'arithmetic' or config.get('conditions') != [operator]:
        raise ValueError(f'{run_dir}: expected arithmetic run for {operator}')
    if set(metrics.get('conditions', {})) != {operator}:
        raise ValueError(f'{run_dir}: metrics do not contain exactly {operator}')
    if record.get('dtype') != 'float32':
        raise ValueError(f'{run_dir}: expected FP32 run')
    return run_dir, record, metrics, config


def _manifest_identity(run_dir):
    rows = [json.loads(line) for line in (run_dir/'manifest.jsonl').read_text().splitlines()]
    if not rows:
        raise ValueError(f'{run_dir}: empty manifest')
    # These operator-specific fields legitimately differ; graph/query/split identity must match.
    ignored = {'condition', 'answer', 'table_hash'}
    return sorted(json.dumps({k: v for k, v in row.items() if k not in ignored}, sort_keys=True)
                  for row in rows)


def _checkpoint_summary(info):
    id_metrics = info['validation_id']
    per_depth = id_metrics.get('accuracy_by_depth', {})
    return {
        'selected_step': info['selection']['best_step'],
        'selected_id_validation_cross_entropy': info['selection']['best_loss'],
        'selected_train_accuracy_cap8': info['training_accuracy_by_loop'][7],
        'selected_id_accuracy_cap8': id_metrics['accuracy_by_loop'][7],
        'selected_id_accuracy_cap8_by_depth': {depth: values[7] for depth, values in sorted(per_depth.items())},
        'pseudo_ood_accuracy_cap8_by_depth': {
            depth: values[7] for depth, values in sorted(info['validation_pseudo_ood']['accuracy_by_depth'].items())
        } if info.get('validation_pseudo_ood') else None,
    }


def analyze(add_dir, sub_dir):
    add = _load(add_dir, 'add')
    sub = _load(sub_dir, 'sub')
    add_dir, add_record, add_metrics, add_config = add
    sub_dir, sub_record, sub_metrics, sub_config = sub
    for key in ('seed', 'data', 'model', 'training', 'prerequisites'):
        if add_config.get(key) != sub_config.get(key):
            raise ValueError(f'Paired configs differ in {key}')
    if add_record.get('device') != sub_record.get('device'):
        raise ValueError('Add/sub runs used different devices')
    if add_record.get('commit_sha') != sub_record.get('commit_sha'):
        raise ValueError('Add/sub runs used different commits')
    if add_record.get('source_files') is None or sub_record.get('source_files') is None:
        raise ValueError('Both runs must record source file fingerprints')
    for path in PAIRED_SOURCE_FILES:
        if (add_record['source_files'].get(path) is None or
                add_record['source_files'].get(path) != sub_record['source_files'].get(path)):
            raise ValueError(f'Add/sub source mismatch: {path}')
    add_env_path, sub_env_path = add_dir/'environment.json', sub_dir/'environment.json'
    if add_env_path.exists() != sub_env_path.exists():
        raise ValueError('Only one run has an environment record')
    if add_env_path.exists():
        add_env, sub_env = json.loads(add_env_path.read_text()), json.loads(sub_env_path.read_text())
        for key in ('python', 'packages', 'hardware'):
            if add_env.get(key) != sub_env.get(key):
                raise ValueError(f'Add/sub environment mismatch: {key}')
    if _manifest_identity(add_dir) != _manifest_identity(sub_dir):
        raise ValueError('Add/sub manifests do not describe the same paired graph/query examples')
    add_result = _checkpoint_summary(add_metrics['conditions']['add'])
    sub_result = _checkpoint_summary(sub_metrics['conditions']['sub'])
    all_depths = sorted(set(add_result['selected_id_accuracy_cap8_by_depth']) &
                        set(sub_result['selected_id_accuracy_cap8_by_depth']), key=int)
    return {
        'analysis': 'paired non-halting Z6 arithmetic controls; selected by each operator’s own cap-8 ID validation CE',
        'add_run': str(add_dir),
        'sub_run': str(sub_dir),
        'seed': add_config['seed'],
        'shared_input_manifest_verified': True,
        'add': add_result,
        'sub': sub_result,
        'sub_minus_add': {
            'selected_id_accuracy_cap8': sub_result['selected_id_accuracy_cap8'] - add_result['selected_id_accuracy_cap8'],
            'selected_id_accuracy_cap8_by_depth': {
                depth: sub_result['selected_id_accuracy_cap8_by_depth'][depth] -
                       add_result['selected_id_accuracy_cap8_by_depth'][depth]
                for depth in all_depths
            },
            'selected_train_accuracy_cap8': sub_result['selected_train_accuracy_cap8'] - add_result['selected_train_accuracy_cap8'],
        },
        'decoy_compute_difference_sub_minus_add': None,
        'compute_difference_note': 'Not measured by these non-halting pilots; requires same-checkpoint adaptive-policy evaluation.',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('add_run', type=Path)
    parser.add_argument('sub_run', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.add_run, args.sub_run), indent=2, sort_keys=True))
