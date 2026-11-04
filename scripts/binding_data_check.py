"""Input-only validity check of binding-probe variants; no model, no checkpoints, no OOD."""
import argparse
from collections import Counter
import copy
import hashlib
import shlex
import sys

import yaml

from src.binding import binding_cases, binding_variants
from src.data.encode import encode
from src.data.generator import group_id, make_dataset, partition
from src.data.solver import unique_path
from src.runtime import Run, digest, load_config, require_smoke_limits


def check_split(pairs, split, count):
    if type(count) is not int or not 1 <= count <= len(pairs):
        raise ValueError('Binding check count must be a positive integer no larger than the available cases')
    probe = pairs[:count]
    cases = binding_cases(probe)  # raises if any variant's solved answers differ from the expected target
    real_tokens = {tuple(encode(p['parallel']['visible'])) for p in pairs}
    path_index, distractor_index, touches = [], Counter(), 0
    token_changes, collisions = Counter(), Counter()
    for pair in probe:
        visible = pair['parallel']['visible']
        audit = pair['parallel']['audit']
        path = unique_path(visible)[0]
        distractor = next(i for i in range(32) if i != path)  # same rule as src/binding.py
        path_index.append(path); distractor_index[distractor] += 1
        a, _, b = visible['edges'][distractor]
        touches += a in visible['query'].values() or b in visible['query'].values()
        original = encode(visible)
        for name, variant in binding_variants(visible).items():
            tokens = encode(variant)
            token_changes[f'{name}:{sum(x != y for x, y in zip(original, tokens))}'] += 1
            collisions[name] += name != 'original' and tuple(tokens) in real_tokens
            if group_id(variant['edges']) != audit['group_id'] or partition(audit['group_id']) != split:
                raise AssertionError(f'{name} changed graph family or split')
            if len(unique_path(variant)) != 1:
                raise AssertionError(f'{name} lost the unique depth-one path')
        if sorted(map(tuple, binding_variants(visible)['edge_order']['edges'])) != sorted(map(tuple, visible['edges'])):
            raise AssertionError('edge_order changed edge contents')
    ids = '\n'.join(p['parallel']['audit']['example_id'] for p in probe)
    return dict(cases=count, variants=sorted(cases), all_variant_targets_checked=True,
                probe_example_ids_sha256=hashlib.sha256(ids.encode()).hexdigest(),
                path_edge_index=dict(min=min(path_index), max=max(path_index), mean=sum(path_index)/count),
                distractor_edge_index_counts={str(k): v for k, v in sorted(distractor_index.items())},
                distractor_touches_query_node=touches,
                token_changes_vs_original=dict(sorted(token_changes.items())),
                variants_equal_to_a_real_puzzle_in_split=dict(collisions))


def run_check(config, run):
    config = copy.deepcopy(config)
    if config['stage'] == 'smoke':
        require_smoke_limits(config)
        config['data'].update(train_depths=[1], validation_depths=[1])
        config['conditions'] = ['parallel']
        config.setdefault('binding', dict(examples_per_split=min(
            16, config['data']['train_examples'], config['data']['validation_examples'])))
        run.record['smoke_overrides'] = 'depth-one binding inputs; resolved config saved'
    run.config = config
    (run.path/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    run.record.update(device='cpu', dtype='n/a (no model)', stage='data_check', config_hash=digest(config))
    data, count = config['data'], config['binding']['examples_per_split']
    # Same make_dataset calls as src/evaluate.replay_source, so these are the probe's source-bank cases.
    train = make_dataset(data['train_examples'], data['train_depths'], config['seed'], 'train')
    validation = make_dataset(data['validation_examples'], data['validation_depths'], config['seed'], 'validation')
    run.metrics.update(stage='data_check', split='ID', optimizer_steps=0, model_executions=0,
                       splits=dict(training=check_split(train, 'train', count),
                                   validation_id=check_split(validation, 'validation', count)))
    run.record['interpretation'] = ('Input-only validity check of binding variants; no model. Distractor edge-index counts '
                                    'document the position confound; they say nothing about model behaviour.')
    run.record['follow_ups'] = 'Team decides whether to add a position-matched distractor variant; no probe or generator change here.'
    run.save()
    return run.metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/binding.yaml')
    parser.add_argument('--member', required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    with Run(cfg, 'binding-variant data check', args.member,
             shlex.join([sys.executable, '-m', 'scripts.binding_data_check', *sys.argv[1:]]),
             config_path=args.config, member=args.member) as run:
        run_check(cfg, run)
