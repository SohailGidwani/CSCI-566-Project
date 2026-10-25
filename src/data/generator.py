"""Random sparse DAG families, unique-path queries, paired operator labels.

Degree-preserving rewiring holds the identified shallow cues constant.
Depths 7–12 are deliberately inaccessible in this first milestone.
"""
import hashlib
import json
import random

import networkx as nx
from networkx.algorithms.flow import preflow_push

from src.data.operators import TABLES, fold, table_hash
from src.data.solver import solve

VERSION = 'degree-matched-flow-v3'
PAIRS = [(a,b) for a in range(24) for b in range(a+1, 24)]
DEGREE_SEED = [(0,1),(0,18),(1,2),(1,18),(1,22),(2,3),(2,9),(2,16),
               (3,4),(3,16),(4,5),(5,6),(5,12),(5,20),(6,7),(6,10),
               (6,11),(6,19),(7,8),(7,14),(8,9),(8,15),(8,21),(9,10),
               (9,21),(10,11),(11,23),(12,13),(14,23),(15,18),(16,20),(17,18)]


def _degree_completion(depth, rng):
    outdeg = [sum(a == i for a,b in DEGREE_SEED) for i in range(24)]
    indeg = [sum(b == i for a,b in DEGREE_SEED) for i in range(24)]
    internal = [i for i in range(1,23) if indeg[i] and outdeg[i]]
    path = [0, *sorted(rng.sample(internal, depth-1)), 23]
    forced = set(zip(path, path[1:]))
    for a,b in forced:
        outdeg[a] -= 1; indeg[b] -= 1
    candidates = [(a,b) for a,b in PAIRS if (a,b) not in forced and not (a in path and b in path)]
    rng.shuffle(candidates)
    residual = _residual_network(outdeg, indeg, candidates)
    preflow_push(residual, 's', 't', residual=residual)
    if residual.graph['flow_value'] != 32-depth:
        return None
    return sorted(forced | {(a,b) for a,b in candidates if residual[a][24+b]['flow'] > 0})


def _residual_network(outdeg, indeg, candidates):
    # Speed-only: same result as nx.maximum_flow on the graph s->i (outdeg), i->24+b (1, shuffled order),
    # 24+i->t (indeg), but builds the residual network directly in build_residual_network's node/edge
    # order (flow choices depend on that order). tests/test_data.py compares against the plain version.
    nodes, edges = ['s'], [('s', i, outdeg[i]) for i in range(24) if outdeg[i] > 0]
    for i in range(24):
        nodes += [i, 24+i] + (['t'] if i == 0 else [])
    for i in range(24):
        edges += [(a, 24+b, 1) for a,b in candidates if a == i]
        if indeg[i] > 0:
            edges.append((24+i, 't', indeg[i]))
    residual = nx.DiGraph()
    residual.__networkx_cache__ = None
    residual.add_nodes_from(nodes)
    residual.add_edges_from(e for u,v,c in edges for e in ((u, v, {'capacity': c}), (v, u, {'capacity': 0})))
    residual.graph['inf'] = 3*sum(c for _,_,c in edges) or 1
    return residual


def namespace_seed(seed, namespace):
    return int(hashlib.sha256(f'{namespace}:{seed}'.encode()).hexdigest()[:16], 16)


def group_id(edges):
    incoming, outgoing = [[] for _ in range(24)], [[] for _ in range(24)]
    for a, _, b in edges:
        incoming[b].append(a); outgoing[a].append(b)
    colors = ['0']*24
    # shortcut: invariant refinement may merge nonisomorphic families; use exact canonical labeling if excessive collisions waste data.
    for _ in range(24):
        colors = [hashlib.sha256(json.dumps([colors[i], sorted(colors[j] for j in incoming[i]),
                          sorted(colors[j] for j in outgoing[i])], separators=(',', ':')).encode()).hexdigest()
                  for i in range(24)]
    return hashlib.sha256(''.join(sorted(colors)).encode()).hexdigest()


def partition(group):
    bucket = int(group[:16], 16) % 100
    return 'train' if bucket < 70 else ('validation' if bucket < 85 else 'id_test')


def augment(visible, seed):
    rng = random.Random(namespace_seed(seed, 'augmentation'))
    names = list(range(24)); rng.shuffle(names)
    edges = [[names[a], r, names[b]] for a,r,b in visible['edges']]
    rng.shuffle(edges)
    q = visible['query']
    return {'edges': edges, 'query': {'source': names[q['source']], 'target': names[q['target']]}}


def _query_candidates(edges, depth):
    outgoing = [[] for _ in range(24)]
    for index, (a, _, b) in enumerate(edges):
        outgoing[a].append((b,index))
    candidates = []
    for source in range(24):
        counts, paths = [0]*24, [None]*24
        counts[source], paths[source] = 1, []
        for a in range(source, 24):
            for b, index in outgoing[a]:
                if counts[a]:
                    paths[b] = paths[a]+[index] if counts[a] == 1 and counts[b] == 0 else None
                    counts[b] = min(2, counts[b]+counts[a])
        candidates.extend((source, b, paths[b]) for b in range(source+1, 24)
                          if counts[b] == 1 and len(paths[b]) == depth)
    return candidates


def generate(depth, seed, split):
    if type(depth) is not int or not 1 <= depth <= 6 or split not in ('train', 'validation', 'id_test'):
        raise ValueError('First milestone is ID-only: depths 1..6; train/validation/id_test')
    rng = random.Random(namespace_seed(seed, f'topology:{split}'))
    rejects = {'degree_completion_failed': 0, 'no_query_at_depth': 0, 'wrong_partition': 0}
    for attempt in range(1, 10001):
        pairs = _degree_completion(depth, rng)
        if pairs is None:
            rejects['degree_completion_failed'] += 1
            continue
        edges = [[a, 0, b] for a,b in pairs]
        candidates = [q for q in _query_candidates(edges, depth) if q[:2] == (0, 23)]
        if not candidates:
            rejects['no_query_at_depth'] += 1
            continue
        group = group_id(edges)
        if partition(group) != split:
            rejects['wrong_partition'] += 1
            continue
        source, target, path = rng.choice(candidates)
        labels_rng = random.Random(namespace_seed(seed, f'labels:{group}'))
        for edge in edges:
            edge[1] = labels_rng.randrange(6)
        gold_labels = [edges[i][1] for i in path]
        visible = augment({'edges': edges, 'query': {'source': source, 'target': target}}, seed)
        example_id = hashlib.sha256(json.dumps(visible, sort_keys=True).encode()).hexdigest()
        paired = {}
        for name, table in TABLES.items():
            answer = fold(gold_labels, table)
            checked, checked_path = solve(visible, table)
            if answer != checked or len(checked_path) != depth:
                raise AssertionError('Generator disagrees with independent solver')
            audit = dict(example_id=example_id, group_id=group, split=split, condition=name,
                         depth=depth, path_edge_ids=checked_path, answer=answer,
                         generator_seed=seed, generator_version=VERSION, table_hash=table_hash(table),
                         true_distractor_count=32-depth, attempts=attempt, rejections=dict(rejects))
            paired[name] = dict(visible=visible, target=answer, audit=audit)
        return paired
    raise RuntimeError(f'Generator exhausted attempts at depth={depth}, seed={seed}: {rejects}')


def make_dataset(n, depths, seed, split):
    depths = list(depths)
    if type(n) is not int or n < 1 or not depths or len(set(depths)) != len(depths):
        raise ValueError('Need positive size and distinct ID depths')
    if any(type(k) is not int or not 1 <= k <= 6 for k in depths):
        raise ValueError('Depths 7–12 stay sealed')
    data = [generate(depths[i % len(depths)], namespace_seed(seed, f'{split}:example:{i}'), split) for i in range(n)]
    random.Random(namespace_seed(seed, 'dataset_order')).shuffle(data)
    return data
