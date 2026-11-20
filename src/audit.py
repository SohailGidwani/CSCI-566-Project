"""Input-only nuisance audit. Oracle labels/counts stay in separate controls."""
import argparse
from collections import Counter
import json
import shlex
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.encode import encode
from src.data.generator import VERSION, augment, group_id, make_dataset
from src.data.operators import TABLES, properties, table_hash
from src.data.solver import solve
from src.runtime import Run, load_config, require_smoke_limits, seed_all


def input_features(visible):
    tokens = np.asarray(encode(visible))
    edges = np.asarray(visible['edges'])
    indeg = np.bincount(edges[:, 2], minlength=24)
    outdeg = np.bincount(edges[:, 0], minlength=24)
    source, target = visible['query']['source'], visible['query']['target']
    features = list(np.bincount(tokens, minlength=32))
    features += [len(np.unique(edges[:, [0, 2]]))]
    for degree in [indeg, outdeg, indeg+outdeg]:
        features += [degree.mean(), degree.std(), degree.min(), degree.max()]
        features += list(np.bincount(degree, minlength=33)[:33])
    features += [indeg[source], outdeg[source], indeg[target], outdeg[target]]
    # Position summaries use only shuffled edge order, never gold-path positions.
    for chunk in np.array_split(edges, 4):
        features += list(np.bincount(chunk[:, 1], minlength=6))
        features += [np.flatnonzero(edges[:, 0] == source).mean() if np.any(edges[:, 0] == source) else -1,
                     np.flatnonzero(edges[:, 2] == target).mean() if np.any(edges[:, 2] == target) else -1]
    return np.asarray(features, dtype=np.float64)


def _classifier(name, seed):
    if name == 'logistic':
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=seed))
    if name == 'forest':
        return RandomForestClassifier(n_estimators=64, max_depth=6, min_samples_leaf=3, random_state=seed, n_jobs=1)
    raise ValueError('Unknown nuisance classifier')


def classifier_report(x_train, y_train, x_test, y_test, groups, seed, bootstrap_samples, permutations, model_name):
    if bootstrap_samples < 1 or permutations < 1:
        raise ValueError('Bootstrap and permutation counts must be positive')
    rng = np.random.default_rng(seed)
    fitted = _classifier(model_name, seed).fit(x_train, y_train)
    correct = fitted.predict(x_test) == y_test
    accuracy = float(correct.mean())
    unique_groups = np.unique(groups)
    by_group = [np.flatnonzero(groups == g) for g in unique_groups]
    boot = [float(correct[np.concatenate([by_group[i] for i in rng.integers(len(by_group), size=len(by_group))])].mean())
            for _ in range(bootstrap_samples)]
    null = []
    for i in range(permutations):
        permuted = rng.permutation(y_train)
        prediction = _classifier(model_name, seed+i+1).fit(x_train, permuted).predict(x_test)
        null.append(float((prediction == y_test).mean()))
    return dict(accuracy=accuracy, bootstrap_95=np.quantile(boot, [.025, .975]).tolist(),
                permutation_p=float((1+sum(v >= accuracy for v in null))/(1+permutations)),
                permutation_null=null, shuffled_label_accuracy=null[0],
                accuracy_by_class={str(k): float(correct[y_test == k].mean()) for k in np.unique(y_test)},
                train_examples=len(y_train), held_out_examples=len(y_test), held_out_groups=len(unique_groups))


def run_audit(config, run):
    if config.get('audit', {}).get('representation') == 'structured':
        from src.structured_audit import run_audit as structured_audit
        return structured_audit(config, run)
    run.record.update(device='cpu', dtype='float64 (scikit-learn)')
    if config['stage'] == 'smoke':
        require_smoke_limits(config)
    seed_all(config['seed'])
    settings = config['audit']
    n = settings['examples_per_split']
    depths = list(range(1, 7))
    print(f'audit: generating {n} train families [{VERSION}]', flush=True)
    train = make_dataset(n, depths, config['seed'], 'train')
    print(f'audit: generating {n} held-out families', flush=True)
    heldout = make_dataset(n, depths, config['seed'], 'validation')
    tr = [p['parallel'] for p in train]; te = [p['parallel'] for p in heldout]
    train_groups = {r['audit']['group_id'] for r in tr}
    test_groups = {r['audit']['group_id'] for r in te}
    if train_groups & test_groups:
        raise AssertionError('Graph-family overlap')
    if len(train_groups) != n or len(test_groups) != n:
        raise ValueError('Audit requires one query per family for the permutation null; regenerate with a new seed')
    for pair in train+heldout:
        for name, r in pair.items():
            if solve(r['visible'], TABLES[name]) != (r['target'], r['audit']['path_edge_ids']):
                raise AssertionError('Independent label mismatch')
        r = pair['parallel']; changed = augment(r['visible'], seed=897)
        if solve(changed, TABLES['parallel'])[0] != r['target'] or group_id(changed['edges']) != r['audit']['group_id']:
            raise AssertionError('Invariance failure')
    x_train = np.stack([input_features(r['visible']) for r in tr])
    x_test = np.stack([input_features(r['visible']) for r in te])
    y_train = np.array([r['audit']['depth'] for r in tr])
    y_test = np.array([r['audit']['depth'] for r in te])
    groups = np.array([r['audit']['group_id'] for r in te])
    kwargs = dict(seed=config['seed'], bootstrap_samples=settings['bootstrap_samples'],
                  permutations=settings['permutations'], groups=groups)
    report = dict(generator_version=VERSION, tables={name: dict(sha256=table_hash(t), **properties(t)) for name,t in TABLES.items()},
                  stage='pilot', split='ID', chance=1/6, split_overlap=0, label_and_invariance_gate=True,
                  nuisance={}, answer_bag={}, answer_as_depth_cue={},
                  feature_contract='visible input only; token counts/unique IDs/degrees/query degrees/shuffled-position summaries')
    for name in ['logistic', 'forest']:
        report['nuisance'][name] = classifier_report(x_train, y_train, x_test, y_test, model_name=name, **kwargs)
        run.metrics.update(report); run.save()
        print(f'audit depth {name}: {report["nuisance"][name]["accuracy"]:.4f}', flush=True)
    report['oracle_distractor_count'] = classifier_report((32-y_train)[:,None], y_train, (32-y_test)[:,None], y_test,
                                                         model_name='forest', **kwargs)
    for condition in TABLES:
        targets_train = np.array([p[condition]['target'] for p in train])
        targets_test = np.array([p[condition]['target'] for p in heldout])
        report['answer_bag'][condition] = classifier_report(x_train[:, :32], targets_train, x_test[:, :32], targets_test,
                                                           model_name='logistic', **kwargs)
        report['answer_as_depth_cue'][condition] = classifier_report(np.eye(6)[targets_train], y_train,
                                                   np.eye(6)[targets_test], y_test, model_name='logistic', **kwargs)
    report['answer_counts_by_depth'] = {name: {str(k): dict(Counter(p[name]['target'] for p in heldout
                          if p[name]['audit']['depth'] == k)) for k in depths} for name in TABLES}
    all_meta = [r['audit'] for r in tr+te]
    report['generation'] = dict(accepted=len(all_meta), attempted=sum(m['attempts'] for m in all_meta),
          rejections={reason: sum(m['rejections'].get(reason, 0) for m in all_meta) for reason in all_meta[0]['rejections']})
    report['generation']['acceptance_rate'] = report['generation']['accepted']/report['generation']['attempted']
    # Pre-registered screening gate: family-held-out evidence, not an arbitrary 17–20% safe band.
    leaks = [name for name,r in report['nuisance'].items()
             if r['permutation_p'] <= .025 and r['bootstrap_95'][0] > 1/6]
    sufficient_resolution = settings['permutations'] >= 39
    report['gate'] = dict(passed=sufficient_resolution and not leaks and report['oracle_distractor_count']['accuracy'] >= .95,
                          status='screened' if sufficient_resolution else 'inconclusive_smoke',
                          depth_leaks_detected=leaks,
                          criterion='two nuisance models: Bonferroni p<=0.025 and lower bootstrap bound > 1/6; oracle >=0.95',
                          limitations='Passing screens these shallow features only; it does not establish absence of leakage. Smoke permutation resolution may be insufficient.')
    run.metrics.update(report)
    run.record['device'], run.record['dtype'] = 'cpu', 'float64 (scikit-learn)'
    run.record['interpretation'] = ('Smoke audit is inconclusive: insufficient permutation resolution; cannot clear serious training.'
                                   if not sufficient_resolution else
                                   ('Nuisance audit gate passed at this sample size; inspect intervals and weak-power limits.'
                                    if report['gate']['passed'] else 'Nuisance gate failed. Investigate generator before serious solver training; no OOD opened.'))
    run.record['follow_ups'] = 'Review query-degree effects and per-depth errors; increase audit power before main training.'
    with (run.path/'manifest.jsonl').open('w') as f:
        for r in tr+te:
            f.write(json.dumps(r['audit'], sort_keys=True)+'\n')
    run.save()
    if not report['gate']['passed'] and config['stage'] != 'smoke':
        raise RuntimeError(f'Leakage gate failed: {leaks}; see metrics.json')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/smoke.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    with Run(cfg, 'input-only nuisance audit', args.member, shlex.join([sys.executable, '-m', 'src.audit', *sys.argv[1:]]),
             config_path=args.config, member=args.member) as run:
        run_audit(cfg, run)
