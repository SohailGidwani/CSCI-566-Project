import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from src.data.encode import encode, decode
from src.data.generator import make_dataset
from src.data.operators import TABLES
from src.data.solver import solve
from src.runtime import ROOT, LEAD, Run, load_config


class QuerySwapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = make_dataset(8, [1], 566, 'train')
        cls.x = torch.tensor([encode(p['parallel']['visible']) for p in cls.pairs])
        cls.y = torch.tensor([p['parallel']['target'] for p in cls.pairs])

    def test_only_endpoints_change_with_unique_direct_path_and_new_answer(self):
        from src.query_swap import make_cases
        cases, summary = make_cases(self.x, self.y, 566)
        self.assertGreater(len(cases), 0)
        self.assertEqual(summary['eligible']+summary['excluded'], 8)
        self.assertEqual(cases, make_cases(self.x, self.y, 566)[0])
        for row in cases:
            original=self.x[row['source_index']].tolist()
            changed=row['swapped_tokens']
            self.assertEqual([i for i,(a,b) in enumerate(zip(original,changed)) if a!=b], [97,98])
            self.assertNotEqual(row['original_target'], row['swapped_target'])
            visible=decode(changed)
            for table in TABLES.values():
                answer,path=solve(visible,table)
                self.assertEqual(answer,row['swapped_target'])
                self.assertEqual(len(path),1)

    def test_same_label_graph_has_no_eligible_cases_and_bad_gold_rejected(self):
        from src.query_swap import make_cases
        x=self.x.clone(); x[:,1:96:3]=24
        cases,summary=make_cases(x,torch.zeros(8,dtype=torch.int64),566)
        self.assertEqual(cases,[])
        self.assertEqual(summary['excluded'],8)
        with self.assertRaises(ValueError):
            make_cases(x,torch.ones(8,dtype=torch.int64),566)

    def test_changed_answers_are_scored_against_the_new_target(self):
        from src.query_swap import summarize
        old=torch.tensor([0,0,0,0]); new=torch.tensor([1,1,1,1])
        orig=torch.nn.functional.one_hot(torch.tensor([0,0,1,1]),6).float()*8
        swap=torch.nn.functional.one_hot(torch.tensor([1,0,1,0]),6).float()*8
        m=summarize(orig,swap,old,new)
        self.assertEqual(m['original_correct'],2)
        self.assertEqual(m['swapped_correct'],2)
        self.assertEqual(m['both_correct'],1)
        self.assertEqual(m['unchanged_predictions'],2)
        self.assertEqual(m['originally_correct_retained_now_wrong'],1)

    def test_smoke_runs_through_queue_without_optimizer_and_preserves_weights(self):
        from scripts.run_queue import run_pending
        cfg=load_config(ROOT/'configs/smoke.yaml')
        cfg['data'].update(train_examples=8,validation_examples=4)
        cfg['training'].update(device='cpu',batch_size=4)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'queue').mkdir()
            (root/'queue/query.yaml').write_text(yaml.safe_dump(dict(task='query_swap',config='configs/smoke.yaml',owner=LEAD,purpose='fixture',expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=cfg):
                result=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(result,{'done':1,'failed':0})
            folder=next((root/'runs').iterdir())
            m=json.loads((folder/'metrics.json').read_text())
            self.assertEqual(m['optimizer_steps'],0)
            self.assertEqual(set(m['pools']),{'train','selection'})
            for arm in m['arms'].values():
                self.assertEqual(arm['weights_before'],arm['weights_after'])
                self.assertTrue(arm['original_replay_passed'])
            self.assertEqual(len(list((folder/'traces').glob('*.pt'))),4)

    def test_real_probe_cannot_use_smoke_or_wrong_member_to_bypass_limits(self):
        from src.query_swap import validate_config
        cfg=load_config(ROOT/'configs/query_swap.yaml')
        with self.assertRaises(PermissionError): validate_config(cfg,'Tyler Davis')
        cfg['stage']='smoke'
        with self.assertRaises(ValueError): validate_config(cfg,LEAD)

    def test_direct_edge_with_second_route_is_not_eligible(self):
        from src.query_swap import make_cases
        edges=[[0,0,1],[2,1,4],[2,0,3],[3,0,4]]
        edges += [[a,0,b] for a in range(5,24) for b in range(a+1,24)][:28]
        visible=dict(edges=edges,query=dict(source=0,target=1))
        cases,summary=make_cases(torch.tensor([encode(visible)]),torch.tensor([0]),566)
        self.assertEqual(cases,[])
        self.assertEqual(summary['excluded'],1)

    def test_original_replay_mismatch_stops_before_query_inference(self):
        from src.query_swap import validate_config, smoke_bank, run_probe
        cfg=load_config(ROOT/'configs/smoke.yaml')
        cfg['data'].update(train_examples=4,validation_examples=4)
        cfg['training'].update(device='cpu',batch_size=4)
        cfg=validate_config(cfg,LEAD)
        with tempfile.TemporaryDirectory() as tmp:
            with Run(cfg,'replay mismatch fixture',LEAD,'unittest',root=Path(tmp)) as run:
                run.metrics.update(model_executions=0,arms={})
                bank=smoke_bank(cfg,run)
                bank['references']['fixed']['train'] += 1
                with self.assertRaisesRegex(ValueError,'replay mismatch'):
                    run_probe(cfg,bank,run,'cpu')
                self.assertEqual(list((run.path/'traces').glob('*.pt')),[])

    def test_frozen_preflight_rejects_bank_manifest_checkpoint_and_source_tampering(self):
        from src.query_swap import frozen_bank, case_identity, make_cases, PROBE_SOURCES, source_hashes, EXPERIMENT
        from src.runtime import digest
        from src.serialization import file_hash
        cfg=load_config(ROOT/'configs/query_swap.yaml')
        cfg['query_swap']['preflight_run']='fixture'
        cases,_=make_cases(self.x,self.y,566)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=root/'runs/fixture';folder.mkdir(parents=True)
            (root/'checkpoint.pt').write_bytes(b'checkpoint fixture')
            bank=dict(pools={p:dict(cases=cases) for p in ('train','selection')},
                      source_trace_hashes={},checkpoints={'fixed':dict(path='checkpoint.pt',sha256=file_hash(root/'checkpoint.pt'))})
            torch.save(bank,folder/'bank.pt');(folder/'manifest.jsonl').write_text('fixture\n')
            record=dict(status='ok',config_hash=digest(cfg),source_files=source_hashes(PROBE_SOURCES))
            metrics=dict(experiment=EXPERIMENT,phase='preflight',model_executions=0,gate_passed=True,
                         bank_sha256=file_hash(folder/'bank.pt'),manifest_sha256=file_hash(folder/'manifest.jsonl'),case_identity=case_identity(bank))
            (folder/'config.yaml').write_text(yaml.safe_dump(cfg))
            (folder/'run.json').write_text(json.dumps(record));(folder/'metrics.json').write_text(json.dumps(metrics))
            frozen_bank(cfg,root)
            for path in (folder/'bank.pt',folder/'manifest.jsonl',root/'checkpoint.pt'):
                old=path.read_bytes();path.write_bytes(old+b'changed')
                with self.assertRaises(ValueError): frozen_bank(cfg,root)
                path.write_bytes(old)
            record['source_files']['src/query_swap.py']='changed'
            (folder/'run.json').write_text(json.dumps(record))
            with self.assertRaises(ValueError): frozen_bank(cfg,root)

if __name__=='__main__':
    unittest.main()
