import copy
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.run_queue import execute_task
from src.runtime import LEAD, Run, load_config
from src.train import run_training


class BindingTests(unittest.TestCase):
    def test_visible_interventions_preserve_topology_or_change_only_the_intended_label(self):
        from src.binding import binding_variants
        from src.data.operators import TABLES
        from src.data.solver import solve
        edges = [[0, 2, 23]] + [[a, (a+b) % 6, b] for a in range(1, 23) for b in range(a+1, 23)][:31]
        visible = {'edges': edges, 'query': {'source': 0, 'target': 23}}
        before = copy.deepcopy(visible)
        variants = binding_variants(visible)
        self.assertEqual(set(variants), {'original', 'edge_order', 'entity_names', 'query_relation', 'distractor_relation'})
        self.assertEqual(visible, before)
        self.assertEqual(variants['edge_order']['edges'][-1], [0, 2, 23])
        self.assertEqual(variants['entity_names']['query'], {'source': 1, 'target': 0})
        self.assertEqual(variants['query_relation']['edges'][0], [0, 3, 23])
        self.assertEqual(variants['distractor_relation']['edges'][0], [0, 2, 23])
        self.assertEqual(variants['distractor_relation']['edges'][1], [1, 4, 2])
        for name, transformed in variants.items():
            for table in TABLES.values():
                answer, path = solve(transformed, table)
                self.assertEqual(answer, 3 if name == 'query_relation' else 2)
                self.assertEqual(len(path), 1)
        variants['original']['edges'][0][1] = 5
        self.assertEqual(visible, before)
        self.assertEqual(variants['entity_names']['edges'][0], [1, 2, 0])
        with self.assertRaises(ValueError):
            binding_variants(dict(visible, depth=1))

    def test_cpu_checkpoint_probe_replays_source_and_rejects_tampering(self):
        from src.binding import diagnose_binding
        cfg = load_config('configs/retrieval_smoke.yaml')
        cfg['training'].update(device='cpu', steps=2, check_every=1)
        cfg['data'].update(train_examples=8, validation_examples=8)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with Run(cfg, 'binding source fixture', LEAD, 'unittest', root=root, run_id='source') as source:
                run_training(cfg, source, LEAD, task='retrieval')
            probe = copy.deepcopy(cfg)
            probe.update(diagnostic_source_run='source', binding={'examples_per_split': 2, 'cap': 8})
            checkpoints = list((source.path/'checkpoints').glob('*.pt'))
            hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints}
            with Run(probe, 'binding probe fixture', 'Tyler Davis', 'unittest', root=root) as run:
                execute_task('binding', probe, run, 'Tyler Davis')
                self.assertEqual(run.metrics['optimizer_steps'], 0)
                self.assertTrue(run.metrics['manifest_replay_verified'])
                self.assertEqual(run.metrics['source_run'], 'source')
                for role in ['selected', 'final']:
                    result = run.metrics['checkpoints'][role]
                    for split in ['training', 'validation_id']:
                        rows = result[split]
                        self.assertEqual(rows['original']['examples'], 2)
                        self.assertEqual(rows['original']['prediction_agreement'], 1.)
                        self.assertEqual(rows['original']['mean_probability_tv'], 0.)
                        self.assertEqual(rows['query_relation']['target_change_fraction'], 1.)
                        for name in ['original', 'edge_order', 'entity_names', 'distractor_relation']:
                            self.assertEqual(rows[name]['target_change_fraction'], 0.)
                        trace = torch.load(run.path/f'traces/{role}-{split}.pt', map_location='cpu', weights_only=True)
                        self.assertEqual(tuple(trace['variants']['original']['tokens'].shape), (2, 100))
                        self.assertEqual(tuple(trace['variants']['original']['logits'].shape), (2, 8, 6))
                        self.assertEqual(tuple(trace['variants']['original']['raw_halt_logits'].shape), (2, 8))
                        self.assertTrue(torch.isfinite(trace['variants']['original']['logits']).all())
            self.assertEqual(hashes, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints})
            for key, value in [('examples_per_split', 0), ('examples_per_split', 65), ('cap', 16)]:
                bad = copy.deepcopy(probe); bad['binding'][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    diagnose_binding(bad, None, LEAD)
            record_path = source.path/'run.json'
            original_record = record_path.read_text()
            record = json.loads(original_record); record['source_files']['src/data/encode.py'] = 'stale'
            record_path.write_text(json.dumps(record))
            with Run(probe, 'bad source fixture', LEAD, 'unittest', root=root) as run:
                with self.assertRaisesRegex(ValueError, 'implementation'):
                    diagnose_binding(probe, run, LEAD)
            record_path.write_text(original_record)
            manifest = source.path/'manifest.jsonl'
            original_manifest = manifest.read_text()
            rows = [json.loads(line) for line in original_manifest.splitlines()]
            rows[0]['answer'] = (rows[0]['answer']+1) % 6
            manifest.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with Run(probe, 'bad replay fixture', LEAD, 'unittest', root=root) as run:
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    diagnose_binding(probe, run, LEAD)
            manifest.write_text(original_manifest)
            checkpoints[0].write_bytes(checkpoints[0].read_bytes()+b'tampered')
            with Run(probe, 'bad checkpoint fixture', LEAD, 'unittest', root=root) as run:
                with self.assertRaisesRegex(ValueError, 'checkpoint hash'):
                    diagnose_binding(probe, run, LEAD)
            bad = copy.deepcopy(probe); bad['stage'] = 'binding'
            with self.assertRaises(PermissionError):
                diagnose_binding(bad, None, 'Tyler Davis')
