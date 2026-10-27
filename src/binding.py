"""Visible-input counterfactuals on existing depth-one checkpoints; no optimization."""
import copy
import hashlib
import json

import torch

from src.data.encode import encode
from src.data.operators import TABLES
from src.data.solver import solve, unique_path
from src.evaluate import replay_source
from src.models.recurrent import RecurrentTransformer


def binding_variants(visible):
    """Change serialization, entity names or one label while retaining a depth-one query."""
    path = unique_path(visible)
    if len(path) != 1:
        raise ValueError('Binding probe requires a direct depth-one query')
    variants = {name: copy.deepcopy(visible) for name in
                ['original', 'edge_order', 'entity_names', 'query_relation', 'distractor_relation']}
    variants['edge_order']['edges'].reverse()
    renamed = variants['entity_names']
    renamed['edges'] = [[(a+1) % 24, r, (b+1) % 24] for a, r, b in renamed['edges']]
    renamed['query'] = {key: (value+1) % 24 for key, value in renamed['query'].items()}
    for name, edge_id in [('query_relation', path[0]),
                          ('distractor_relation', next(i for i in range(32) if i != path[0]))]:
        edge = variants[name]['edges'][edge_id]
        edge[1] = (edge[1]+1) % 6
    return variants


def binding_cases(pairs):
    """Independent labels and ordinary atomic tokens; intervention metadata stays separate."""
    cases = {}
    for pair in pairs:
        for name, visible in binding_variants(pair['parallel']['visible']).items():
            expected = (pair['parallel']['target'] + (name == 'query_relation')) % 6
            if {solve(visible, table)[0] for table in TABLES.values()} != {expected}:
                raise ValueError('Binding intervention changed target semantics unexpectedly')
            cases.setdefault(name, []).append(dict(tokens=encode(visible), target=expected,
                                                   example_id=pair['parallel']['audit']['example_id']))
    return cases


@torch.no_grad()
def diagnose_binding(config, run, member):
    """Use fixed interventions on selected/final checkpoints without changing weights."""
    probe = config.get('binding', {})
    count, cap = probe.get('examples_per_split'), probe.get('cap')
    if (type(count) is not int or not 1 <= count <= 64 or cap != 8
            or config['stage'] not in ('binding', 'smoke')
            or config['conditions'] != ['parallel']
            or config['data']['train_depths'] != [1] or config['data']['validation_depths'] != [1]):
        raise ValueError('Binding requires depth-one parallel data, cap 8 and 1..64 examples per split')
    source, source_metrics, train, validation, device = replay_source(config, run, member, 'retrieval')
    if min(len(train), len(validation)) < count:
        raise ValueError('Binding case count exceeds the source split size')
    splits = {'training': binding_cases(train[:count]), 'validation_id': binding_cases(validation[:count])}
    run.metrics.update(stage='pilot', split='ID', diagnostic='input_binding_probe',
                       source_run=config['diagnostic_source_run'], manifest_replay_verified=True,
                       optimizer_steps=0, cap=cap, examples_per_split=count, checkpoints={})
    trace_dir = run.path/'traces'
    trace_dir.mkdir(exist_ok=True)
    for role, suffix, hash_key in [('selected', '', 'checkpoint_id'), ('final', '-last', 'last_checkpoint_id')]:
        checkpoint = source/f'checkpoints/parallel{suffix}.pt'
        checkpoint_id = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if checkpoint_id != source_metrics['conditions']['parallel'][hash_key]:
            raise ValueError(f'{role} checkpoint hash mismatch')
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        mc = config['model']
        model = RecurrentTransformer(mc['width'], mc['attention_heads'], mc['ffn_width'], mc['dropout']).to(device)
        model.load_state_dict(payload['model'])
        model.eval()
        result = run.metrics['checkpoints'][role] = dict(step=payload['steps'], checkpoint_id=checkpoint_id)
        for split, cases in splits.items():
            result[split] = {}
            saved = dict(checkpoint_id=checkpoint_id, variants={},
                         example_ids=[row['example_id'] for row in cases['original']])
            for name, rows in cases.items():
                tokens = torch.tensor([row['tokens'] for row in rows], dtype=torch.int64, device=device)
                targets = torch.tensor([row['target'] for row in rows], dtype=torch.int64)
                traces = [tuple(x.cpu() for x in model.rollout(batch, cap))
                          for batch in tokens.split(config['training']['batch_size'])]
                logits = torch.cat([t[0] for t in traces])
                raw_head = torch.cat([t[1] for t in traces])
                if not bool(torch.isfinite(logits).all() and torch.isfinite(raw_head).all()):
                    raise FloatingPointError('Nonfinite binding-probe output')
                probabilities, predictions = logits[:, -1].softmax(-1), logits[:, -1].argmax(-1)
                if name == 'original':
                    original_probabilities, original_predictions, original_targets = probabilities, predictions, targets
                result[split][name] = dict(examples=count, accuracy=float((predictions == targets).float().mean()),
                    prediction_agreement=float((predictions == original_predictions).float().mean()),
                    mean_probability_tv=float((probabilities-original_probabilities).abs().sum(-1).mean()/2),
                    target_change_fraction=float((targets != original_targets).float().mean()))
                saved['variants'][name] = dict(tokens=tokens.cpu(), targets=targets, logits=logits, raw_halt_logits=raw_head)
            torch.save(saved, trace_dir/f'{role}-{split}.pt')
            rows = result[split]
            print(f'{role} {split}: original={rows["original"]["accuracy"]:.4f} '
                  f'order_agreement={rows["edge_order"]["prediction_agreement"]:.4f} '
                  f'rename_agreement={rows["entity_names"]["prediction_agreement"]:.4f} '
                  f'query_change_accuracy={rows["query_relation"]["accuracy"]:.4f} '
                  f'distractor_agreement={rows["distractor_relation"]["prediction_agreement"]:.4f}', flush=True)
            run.save()
    run.record['interpretation'] = 'Fixed input interventions on existing checkpoints; sensitivity is evidence to investigate, not an exclusive root cause or learned-composition claim.'
    run.record['follow_ups'] = 'Compare relevant-label response with distractor/renaming/order changes before deciding any separately labeled encoder ablation. No automatic training; sealed depths remain untouched.'
    return run.metrics
