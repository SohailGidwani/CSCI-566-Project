import copy
import itertools
import json
from pathlib import Path
import random
import unittest
from unittest import mock

import networkx as nx

from src.data import generator
from src.data.operators import TABLES, fold, properties, table_hash
from src.data.generator import generate, make_dataset, group_id, partition, augment, _degree_completion, DEGREE_SEED, PAIRS
from src.data.solver import solve
from src.data.encode import encode, decode
from src.data.stats import dataset_statistics


class OperatorTests(unittest.TestCase):
    def test_tables_exactly_match_brief_and_algebra(self):
        spec = json.loads(Path('configs/project_spec_v3.json').read_text())
        for name, table in TABLES.items():
            self.assertEqual([list(r) for r in table], spec['operators'][name]['table'])
            p = properties(table)
            self.assertTrue(p['latin'])
            self.assertEqual(p['associativity_failures'] == 0, name in ['parallel', 'add'])
            self.assertEqual(len(table_hash(table)), 64)
        self.assertEqual(properties(TABLES['sub'])['associativity_failures'], 144)
        perms = list(itertools.permutations(range(3)))
        for a, b in itertools.product(range(6), repeat=2):
            self.assertEqual(TABLES['parallel'][a][b], perms.index(tuple(perms[a][perms[b][i]] for i in range(3))))

    def test_decoy_identity_and_invalid_labels(self):
        rng = random.Random(566)
        for _ in range(200):
            chain = [rng.randrange(6) for _ in range(rng.randint(1, 30))]
            self.assertEqual(fold(chain, TABLES['sub']), (chain[0]-sum(chain[1:])) % 6)
        for labels in [[], [-1], [6], [True]]:
            with self.assertRaises(ValueError):
                fold(labels, TABLES['parallel'])


class DataTests(unittest.TestCase):
    def test_constructive_degree_completion_covers_all_requested_depths(self):
        expected = ([sum(a == i for a,b in DEGREE_SEED) for i in range(24)],
                    [sum(b == i for a,b in DEGREE_SEED) for i in range(24)])
        for depth in range(1, 7):
            rng = random.Random(566+depth)
            found = None
            for _ in range(100):
                found = _degree_completion(depth, rng)
                if found is not None:
                    break
            self.assertIsNotNone(found, msg=f'depth {depth} cannot complete fixed degrees')
            self.assertEqual(len(found), 32)
            actual = ([sum(a == i for a,b in found) for i in range(24)],
                      [sum(b == i for a,b in found) for i in range(24)])
            self.assertEqual(actual, expected)
    @classmethod
    def setUpClass(cls):
        cls.records = make_dataset(24, [1, 2, 3, 4, 5, 6], 566, 'train')

    def test_paired_labels_match_independent_solver_and_encoding(self):
        for pair in self.records:
            visible = pair['parallel']['visible']
            for name, rec in pair.items():
                self.assertEqual(rec['visible'], visible)
                answer, path = solve(visible, TABLES[name])
                self.assertEqual(rec['target'], answer)
                self.assertEqual(len(path), rec['audit']['depth'])
                self.assertEqual(path, rec['audit']['path_edge_ids'])
                self.assertEqual(rec['audit']['true_distractor_count'], 32-len(path))
                self.assertEqual(rec['audit']['table_hash'], table_hash(TABLES[name]))
            tokens = encode(visible)
            self.assertEqual(len(tokens), 100)
            self.assertEqual(set(tokens[1:96:3]) - set(range(24, 30)), set())
            self.assertEqual(tokens[96], 30)
            self.assertEqual(tokens[99], 31)
            self.assertEqual(decode(tokens), visible)

    def test_renaming_and_reordering_keep_group_split_answer(self):
        for pair in self.records[:6]:
            rec = pair['parallel']
            renamed = augment(rec['visible'], 897)
            self.assertEqual(solve(renamed, TABLES['parallel'])[0], rec['target'])
            self.assertEqual(group_id(renamed['edges']), rec['audit']['group_id'])
            self.assertEqual(partition(group_id(renamed['edges'])), 'train')
        self.assertEqual(self.records, make_dataset(24, list(range(1, 7)), 566, 'train'))

    def test_group_partitions_and_proxy_never_touch_ood(self):
        val = make_dataset(12, [1, 2, 3, 4, 5, 6], 566, 'validation')
        train_groups = {p['parallel']['audit']['group_id'] for p in self.records}
        val_groups = {p['parallel']['audit']['group_id'] for p in val}
        self.assertFalse(train_groups & val_groups)
        self.assertEqual({p['parallel']['audit']['depth'] for p in val}, set(range(1, 7)))
        for depth in [0, 7, 12]:
            with self.assertRaises(ValueError):
                generate(depth, 566, 'train')
        with self.assertRaises(ValueError):
            generate(1, 566, 'ood')

    def test_degree_matched_revision_removes_identified_nuisance_cues(self):
        signatures = []
        for pair in self.records:
            v = pair['parallel']['visible']
            indeg, outdeg = [0]*24, [0]*24
            for a, _, b in v['edges']:
                indeg[b] += 1; outdeg[a] += 1
            s, t = v['query']['source'], v['query']['target']
            self.assertEqual((indeg[s], outdeg[s], indeg[t], outdeg[t]), (0, 2, 2, 0))
            signatures.append((sorted(indeg), sorted(outdeg), sorted(a+b for a,b in zip(indeg,outdeg))))
        self.assertTrue(all(signature == signatures[0] for signature in signatures))
        self.assertGreater(len({p['parallel']['audit']['group_id'] for p in self.records}), 20)

    def test_input_boundary_and_bad_graphs_are_rejected(self):
        visible = self.records[0]['parallel']['visible']
        for extra in ['depth', 'path_edge_ids', 'answer', 'true_distractor_count', 'seed', 'audit']:
            bad = dict(visible, **{extra: 1})
            with self.assertRaises(ValueError):
                encode(bad)
        for kind in ['duplicate', 'self_loop', 'out_of_range', 'bad_relation', 'cycle']:
            bad = copy.deepcopy(visible)
            if kind == 'duplicate': bad['edges'][1] = bad['edges'][0][:]
            if kind == 'self_loop': bad['edges'][0][2] = bad['edges'][0][0]
            if kind == 'out_of_range': bad['edges'][0][0] = 24
            if kind == 'bad_relation': bad['edges'][0][1] = -1
            if kind == 'cycle':
                a, _, b = bad['edges'][0]; bad['edges'][1] = [b, 0, a]
            with self.assertRaises(ValueError, msg=kind):
                encode(bad)
        for bad in [[0]*99, [0]*100, encode(visible)[:-1]+[0]]:
            with self.assertRaises(ValueError):
                decode(bad)

    def test_solver_rejects_two_paths_and_unreachable_query(self):
        edges = [[0, 0, 1], [1, 1, 3], [0, 2, 2], [2, 3, 3]]
        edges += [[a, 0, b] for a in range(4, 24) for b in range(a+1, 24)][:28]
        visible = {'edges': edges, 'query': {'source': 0, 'target': 3}}
        with self.assertRaisesRegex(ValueError, 'unique'):
            solve(visible, TABLES['parallel'])
        visible['query'] = {'source': 3, 'target': 0}
        with self.assertRaisesRegex(ValueError, 'unique'):
            solve(visible, TABLES['parallel'])

    def test_dataset_statistics_counts_are_consistent(self):
        stats = dataset_statistics(self.records)
        self.assertEqual(stats['examples'], 24)
        self.assertEqual(stats['examples_by_depth'], {str(k): 4 for k in range(1, 7)})
        self.assertTrue(stats['identical_degree_signature'])
        self.assertEqual(stats['query_degrees'], [(0, 2, 2, 0)])
        for name in TABLES:
            self.assertEqual(sum(stats['answers'][name]['overall'].values()), 24)
        self.assertEqual(sum(stats['edge_label_counts'].values()), 24*32)
        self.assertEqual(sum(stats['path_label_counts'].values()), sum(4*k for k in range(1, 7)))
        with self.assertRaises(ValueError):
            dataset_statistics([])


def _reference_degree_completion(depth, rng):
    # Unoptimized degree-matched-flow-v3 builder (plain nx.maximum_flow), kept as the comparison baseline.
    outdeg = [sum(a == i for a,b in DEGREE_SEED) for i in range(24)]
    indeg = [sum(b == i for a,b in DEGREE_SEED) for i in range(24)]
    internal = [i for i in range(1,23) if indeg[i] and outdeg[i]]
    path = [0, *sorted(rng.sample(internal, depth-1)), 23]
    forced = set(zip(path, path[1:]))
    for a,b in forced:
        outdeg[a] -= 1; indeg[b] -= 1
    graph = nx.DiGraph()
    for i in range(24):
        graph.add_edge('s', i, capacity=outdeg[i])
        graph.add_edge(24+i, 't', capacity=indeg[i])
    candidates = [(a,b) for a,b in PAIRS if (a,b) not in forced and not (a in path and b in path)]
    rng.shuffle(candidates)
    for a,b in candidates:
        graph.add_edge(a, 24+b, capacity=1)
    amount, flow = nx.maximum_flow(graph, 's', 't')
    if amount != 32-depth:
        return None
    return sorted(forced | {(a,b) for a,b in candidates if flow[a].get(24+b, 0)})


class GeneratorSpeedupTests(unittest.TestCase):
    def test_fast_degree_completion_matches_reference_builds(self):
        for depth in range(1, 7):
            fast, reference = random.Random(566+depth), random.Random(566+depth)
            for _ in range(200):
                self.assertEqual(_degree_completion(depth, fast), _reference_degree_completion(depth, reference))

    def test_fixed_seed_puzzles_identical_to_reference_generator(self):
        for depth in range(1, 7):
            for split in ['train', 'validation', 'id_test']:
                for seed in [566, 7]:
                    fast = generate(depth, seed, split)
                    with mock.patch.object(generator, '_degree_completion', _reference_degree_completion):
                        reference = generate(depth, seed, split)
                    for name in TABLES:
                        got, want = fast[name], reference[name]
                        self.assertEqual(got['visible'], want['visible'])
                        self.assertEqual(got['target'], want['target'])
                        self.assertEqual(got['audit']['group_id'], want['audit']['group_id'])
                        self.assertEqual(got['audit']['split'], want['audit']['split'])
                    self.assertEqual(fast, reference)
