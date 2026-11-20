import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import yaml
from src.runtime import ROOT,LEAD,load_config
from src.data.generator import generate,augment


class StructuredAuditTests(unittest.TestCase):
    def test_visible_features_match_encoder_and_ignore_edge_order(self):
        from src.structured_audit import features,flag_patterns,direct_edge
        from src.models.structured import StructuredTransformer
        from src.data.encode import encode
        model=StructuredTransformer(32,4,128)
        for k in (1,2,6):
            v=generate(k,566,'train')['parallel']['visible']
            codes=(model.endpoint_flags(torch.tensor([encode(v)]))[0].long()*torch.tensor([1,2,4,8])).sum(-1).numpy()
            self.assertTrue(np.array_equal(flag_patterns(v),codes));self.assertEqual(direct_edge(v),k==1)
            reordered=copy.deepcopy(v);reordered['edges'].reverse()
            self.assertTrue(np.array_equal(features(v),features(reordered)))
            self.assertTrue(np.isfinite(features(v)).all())
            with self.assertRaises(ValueError):features(dict(v,depth=k))

    def test_familywise_gate_retains_full_depth_signal(self):
        from src.structured_audit import screening
        result={d:{m:dict(permutation_p=.01,bootstrap_95=[.3,.4]) for m in ('logistic','forest')} for d in ('all_depths','multi_edge')}
        gate=screening(result,99,1.)
        self.assertFalse(gate['all_depths_passed']);self.assertFalse(gate['multi_edge_passed'])
        result['multi_edge']={m:dict(permutation_p=.5,bootstrap_95=[.17,.23]) for m in ('logistic','forest')}
        gate=screening(result,99,1.);self.assertFalse(gate['all_depths_passed']);self.assertTrue(gate['multi_edge_passed'])
        self.assertFalse(gate['training_authorized'])
        self.assertFalse(screening(result,19,1.)['multi_edge_passed'])
        self.assertFalse(screening(result,99,.9)['multi_edge_passed'])

    def test_config_prevents_smoke_expansion_and_ood(self):
        from src.structured_audit import normalize
        c=load_config(ROOT/'configs/structured_audit.yaml');normalize(c)
        for field,value in (('permutations',19),('examples_per_split',100),('representation','other')):
            bad=copy.deepcopy(c);bad['audit'][field]=value
            with self.assertRaises(ValueError):normalize(bad)
        c=load_config(ROOT/'configs/smoke.yaml');c['data']['validation_depths']=[7]
        with self.assertRaises(ValueError):normalize(c)

    def test_actual_queued_cpu_smoke_logs_all_four_screens(self):
        from scripts.run_queue import run_pending
        c=load_config(ROOT/'configs/smoke.yaml');c['audit'].update(representation='structured',examples_per_split=60,permutations=1,bootstrap_samples=10)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            (root/'queue/smoke.yaml').write_text(yaml.safe_dump(dict(task='audit',config='configs/smoke.yaml',purpose='structured audit test',owner=LEAD,expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=c):result=run_pending(root,LEAD,1)
            self.assertEqual(result,dict(done=1,failed=0));p=next((root/'runs').iterdir());m=json.loads((p/'metrics.json').read_text())
            self.assertEqual(m['experiment'],'structured_input_audit_v1');self.assertEqual(m['model_executions'],0)
            self.assertEqual(m['direct_edge_control']['correct'],120);self.assertEqual(m['oracle_distractor_count']['accuracy'],1.)
            self.assertEqual(set(m['screens']),{'all_depths','multi_edge'})
            self.assertFalse(m['gate']['training_authorized']);self.assertEqual(m['gate']['status'],'inconclusive_smoke')
            self.assertTrue((root/f'notes/runs/{p.name}.md').exists());self.assertTrue((p/'manifest.jsonl').exists())
