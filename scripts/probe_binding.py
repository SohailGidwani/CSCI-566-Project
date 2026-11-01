"""CPU visible-only probes: surface features vs a query-edge positive control.

Not a leakage-gate clearance and not a solver-architecture diagnosis.
Requires depth-1 configs. Asserts deterministic direct query-edge lookup first.
Logged through the shared Run recorder.
"""
import argparse
import shlex
import sys

import numpy as np

from sklearn.linear_model import LogisticRegression

from src.audit import _classifier, input_features
from src.data.encode import encode
from src.data.generator import VERSION, make_dataset
from src.runtime import Run, load_config, require_smoke_limits, seed_all, write_json


def query_edge_label(visible):
    """Relation on the unique visible edge from query source to query target."""
    query = visible['query']
    labels = [relation for source, relation, target in visible['edges']
              if source == query['source'] and target == query['target']]
    if len(labels) != 1:
        raise AssertionError(
            f'Direct query-edge lookup expected exactly one source→target edge; found {len(labels)}')
    return labels[0]


def query_edge_one_hot(visible):
    """Length-6 one-hot of the visible query-edge relation (binding positive control)."""
    vec = np.zeros(6, dtype=np.float64)
    vec[int(query_edge_label(visible))] = 1.0
    return vec


def assert_direct_edge_gate(pairs):
    """Fail loudly unless every table target equals the visible query-edge relation."""
    checked = 0
    for pair in pairs:
        visible = next(iter(pair.values()))['visible']
        label = query_edge_label(visible)
        encode(visible)  # visible-only contract; encoding must succeed
        for name, rec in pair.items():
            if rec['target'] != label:
                raise AssertionError(
                    f'Direct query-edge gate failed: condition={name} target={rec["target"]} edge={label}')
            checked += 1
    return checked


def training_constant_class(y_train):
    """Majority answer from training counts only; smallest class index on ties."""
    counts = np.bincount(np.asarray(y_train), minlength=6)
    return int(np.argmax(counts)), counts.tolist()


def _require_depth_one(depths_train, depths_val):
    if list(depths_train) != [1] or list(depths_val) != [1]:
        raise ValueError(
            f'probe_binding requires depth-1 train/validation depths; got {depths_train!r} / {depths_val!r}')


def _probe_set(name, x_train, y_train, x_test, y_test, seed, chance, constant_accuracy):
    prediction = _classifier(name, seed).fit(x_train, y_train).predict(x_test)
    accuracy = float((prediction == y_test).mean())
    return dict(
        accuracy=accuracy,
        vs_chance=accuracy - chance,
        vs_constant_baseline=accuracy - constant_accuracy,
        accuracy_by_class={str(k): float((prediction == y_test)[y_test == k].mean())
                           for k in np.unique(y_test)},
    )


def probe_binding(config, run):
    """Run the shallow visible probe and write metrics into the active Run."""
    if config['stage'] == 'smoke':
        require_smoke_limits(config)
    seed_all(config['seed'], config['training'].get('cpu_threads', 1))
    run.record.update(device='cpu', dtype='float64 (scikit-learn)')
    data_cfg = config['data']
    depths_train = list(data_cfg['train_depths'])
    depths_val = list(data_cfg['validation_depths'])
    _require_depth_one(depths_train, depths_val)
    n_train = int(data_cfg.get('train_examples') or config.get('audit', {}).get('examples_per_split'))
    n_val = int(data_cfg.get('validation_examples') or config.get('audit', {}).get('examples_per_split'))
    if n_train < 1 or n_val < 1:
        raise ValueError('Need positive train/validation example counts')

    print(f'binding probe: generating {n_train} train / {n_val} held-out [{VERSION}]', flush=True)
    train = make_dataset(n_train, depths_train, config['seed'], 'train')
    heldout = make_dataset(n_val, depths_val, config['seed'], 'validation')
    tr = [p['parallel'] for p in train]
    te = [p['parallel'] for p in heldout]
    train_groups = {r['audit']['group_id'] for r in tr}
    test_groups = {r['audit']['group_id'] for r in te}
    if train_groups & test_groups:
        raise AssertionError('Graph-family overlap between train and held-out')

    checked = assert_direct_edge_gate(train + heldout)
    print(f'binding probe: direct-edge gate passed on {checked} targets', flush=True)

    y_train = np.array([r['target'] for r in tr])
    y_test = np.array([r['target'] for r in te])
    x_surface_train = np.stack([input_features(r['visible']) for r in tr])
    x_surface_test = np.stack([input_features(r['visible']) for r in te])
    x_bind_train = np.stack([query_edge_one_hot(r['visible']) for r in tr])
    x_bind_test = np.stack([query_edge_one_hot(r['visible']) for r in te])
    assert x_surface_train.shape[1] == x_surface_test.shape[1] == 180
    assert x_bind_train.shape[1] == x_bind_test.shape[1] == 6

    chance = 1 / 6
    constant_class, training_counts = training_constant_class(y_train)
    constant_accuracy = float((y_test == constant_class).mean())

    surface, positive, shuffled = {}, {}, {}
    rng = np.random.default_rng(config['seed'])
    y_train_shuf = rng.permutation(y_train)
    for name in ['logistic', 'forest']:
        surface[name] = _probe_set(name, x_surface_train, y_train, x_surface_test, y_test,
                                   config['seed'], chance, constant_accuracy)
        shuffled[name] = _probe_set(name, x_surface_train, y_train_shuf, x_surface_test, y_test,
                                    config['seed'], chance, constant_accuracy)
        print(f'binding probe surface {name}: accuracy={surface[name]["accuracy"]:.4f}', flush=True)
        print(f'binding probe shuffled-label {name}: accuracy={shuffled[name]["accuracy"]:.4f}', flush=True)
    det_pred = x_bind_test.argmax(axis=1)
    det_acc = float((det_pred == y_test).mean())
    positive['deterministic_argmax'] = dict(
        accuracy=det_acc,
        vs_chance=det_acc - chance,
        vs_constant_baseline=det_acc - constant_accuracy,
        accuracy_by_class={str(k): float((det_pred == y_test)[y_test == k].mean())
                           for k in np.unique(y_test)},
    )
    log_pred = (LogisticRegression(C=1e6, max_iter=2000, random_state=config['seed'])
                .fit(x_bind_train, y_train).predict(x_bind_test))
    log_acc = float((log_pred == y_test).mean())
    positive['logistic'] = dict(
        accuracy=log_acc,
        vs_chance=log_acc - chance,
        vs_constant_baseline=log_acc - constant_accuracy,
        accuracy_by_class={str(k): float((log_pred == y_test)[y_test == k].mean())
                           for k in np.unique(y_test)},
    )
    print(f'binding probe positive-control deterministic_argmax: accuracy={det_acc:.4f}', flush=True)
    print(f'binding probe positive-control logistic: accuracy={log_acc:.4f}', flush=True)

    result = dict(
        kind='descriptive_visible_probe',
        interpretation=('Surface = audit input_features (nuisance/leakage-style). '
                        'Shuffled-label = same surface features with permuted train labels (negative control). '
                        'Positive control = one-hot visible query-edge relation; deterministic argmax is '
                        'exact by construction after the direct-edge gate, and logistic is a plumbing check. '
                        'Descriptive only; not leakage-gate clearance and not evidence about the '
                        'recurrent solver architecture. Direct-edge 400/400 on the real retrieval '
                        'run is from Sohail\'s logged review of saved tokens, not this probe.'),
        generator_version=VERSION,
        feature_contract={
            'surface': 'visible input only via src.audit.input_features (180-d)',
            'positive_control': 'one-hot of unique visible query-edge relation (6-d)',
        },
        seed=config['seed'],
        train_depths=depths_train,
        validation_depths=depths_val,
        train_examples=len(y_train),
        held_out_examples=len(y_test),
        train_groups=len(train_groups),
        held_out_groups=len(test_groups),
        split_overlap=0,
        chance=chance,
        direct_edge_gate=dict(passed=True, targets_checked=checked,
                              rule='unique visible source→target edge relation equals every table target'),
        constant_baseline={
            'selection': 'global training-answer counts; smallest class on ties',
            'class': constant_class,
            'training_counts': training_counts,
            'held_out_accuracy': constant_accuracy,
        },
        probes={'surface': surface, 'shuffled_label': shuffled, 'positive_control': positive},
    )
    run.metrics.update(result)
    run.record['interpretation'] = result['interpretation']
    run.record['follow_ups'] = (
        'Keep this descriptive; interpret trained-checkpoint binding separately via the Sohail '
        'intervention probe. Preserve the earlier notes/probes/retrieval_smoke artifact as historical '
        'pre-logger output without inventing missing timings.')
    write_json(run.path/'binding_probe.json', result)
    run.save()
    print(f'binding probe: wrote runs/{run.run_id}/binding_probe.json and run note', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/retrieval_smoke.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    command = shlex.join([sys.executable, '-m', 'scripts.probe_binding', *sys.argv[1:]])
    with Run(cfg, 'CPU visible-only shallow binding probe', args.member, command,
             config_path=args.config, member=args.member) as run:
        probe_binding(cfg, run)
