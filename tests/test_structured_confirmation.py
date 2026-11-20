import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import yaml
from src.runtime import ROOT,LEAD,Run,load_config
from tests.test_structured import cfg_small


class ConfirmationTests(unittest.TestCase):
    def test_pair_generation_freezes_disjoint_valid_views(self):
        from src.structured_confirmation import validate_config,build_bank,validate_bank
        c=validate_config(cfg_small(),LEAD);bank=build_bank(c,set(),'fixture')
        validate_bank(bank,c,set(),'fixture')
        self.assertEqual(bank['views']['original'].shape,(2,2,100))
        self.assertEqual(len(set(bank['groups'])),2)
        excluded={bank['groups'][0]}
        again=build_bank(c,excluded,'fixture');self.assertFalse(excluded.intersection(again['groups']))
        for field in ('targets','views'):
            bad=copy.deepcopy(bank)
            if field=='targets':bad[field][0,0]=99
            else:bad['views']['entity_names'][0,0,1]=99
            with self.assertRaises(ValueError):validate_bank(bad,c,set(),'fixture')

    def test_confirmation_gate_is_paired_and_per_view(self):
        from src.structured_confirmation import passes
        views={v:dict(families=400,both_correct=360) for v in ('original','entity_names','edge_order')}
        self.assertTrue(passes(views))
        views['entity_names']['both_correct']=359;self.assertFalse(passes(views))

    def test_actual_queue_smoke_has_zero_updates_and_unchanged_weights(self):
        from scripts.run_queue import run_pending
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'queue').mkdir()
            (root/'queue/smoke.yaml').write_text(yaml.safe_dump(dict(task='structured_confirmation',config='configs/smoke.yaml',owner=LEAD,purpose='test',expected_wall_time='seconds')))
            with patch('scripts.run_queue.load_config',return_value=cfg_small()):result=run_pending(root=root,member=LEAD,limit=1)
            self.assertEqual(result,dict(done=1,failed=0));p=next((root/'runs').iterdir());m=json.loads((p/'metrics.json').read_text())
            self.assertEqual(m['optimizer_steps'],0);self.assertEqual(m['parameter_hash_before'],m['parameter_hash_after'])
            self.assertFalse(m['confirmation_gate_passed']);self.assertTrue(m['fixture_untrained'])
            self.assertEqual(set(m['views']),{'original','entity_names','edge_order'})
            self.assertEqual(len(list((p/'traces').glob('*.pt'))),3)

    def test_real_guards_and_source_tamper_fail_before_inference(self):
        from src.structured_confirmation import validate_config,run_confirmation
        c=load_config(ROOT/'configs/structured_confirmation_evaluate.yaml')
        with self.assertRaises(PermissionError):validate_config(c,'Tyler Davis')
        bad=copy.deepcopy(c);bad['confirmation']['families']=401
        with self.assertRaises(ValueError):validate_config(bad,LEAD)
        bad=cfg_small();bad['confirmation']=dict(phase='evaluate',families=400)
        with self.assertRaises(ValueError):validate_config(bad,LEAD)
        with tempfile.TemporaryDirectory() as tmp:
            with patch('src.structured_confirmation.require_training_machine'),patch('src.structured_confirmation.source',side_effect=ValueError('changed candidate')),patch('src.structured_confirmation.model_for') as build:
                with self.assertRaisesRegex(ValueError,'candidate'):
                    with Run(c,'guard fixture',LEAD,'unittest',root=tmp) as run:run_confirmation(c,run,LEAD)
                build.assert_not_called()

    def test_exclusions_use_verified_manifest_group_ids_only(self):
        from src.structured_confirmation import exclusions,EXCLUSION_RUNS
        from src.serialization import file_hash
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rid in EXCLUSION_RUNS:
                path=root/'runs'/rid;path.mkdir(parents=True)
                (path/'run.json').write_text(json.dumps(dict(status='ok')))
                (path/'manifest.jsonl').write_text(json.dumps(dict(group_id='a',pool='acceptance'))+'\n')
                (path/'metrics.json').write_text(json.dumps(dict(manifest_sha256=file_hash(path/'manifest.jsonl'))))
            groups,hashes=exclusions(root);self.assertEqual(groups,{'a'});self.assertEqual(len(hashes),2)
            (path/'manifest.jsonl').write_text('changed')
            with self.assertRaises(ValueError):exclusions(root)

    def test_partial_attempt_claim_blocks_a_second_model_build(self):
        from src.structured_confirmation import run_confirmation,validate_config,build_bank
        c=load_config(ROOT/'configs/structured_confirmation_evaluate.yaml')
        bank=build_bank(validate_config(cfg_small(),LEAD),set(),'fixture')
        with tempfile.TemporaryDirectory() as tmp:
            with patch('src.structured_confirmation.require_training_machine'),patch('src.structured_confirmation.source',return_value={}),patch('src.structured_confirmation.exclusions',return_value=(set(),{})),patch('src.structured_confirmation.frozen_bank',return_value=bank),patch('src.structured_confirmation.select_device',return_value=torch.device('cpu')),patch('src.structured_confirmation.model_for',side_effect=RuntimeError('fixture interruption')) as build:
                with self.assertRaisesRegex(RuntimeError,'fixture interruption'):
                    with Run(c,'first attempt',LEAD,'unittest',root=tmp) as run:run_confirmation(c,run,LEAD)
                build.reset_mock()
                with self.assertRaisesRegex(FileExistsError,'confirmation'):
                    with Run(c,'second attempt',LEAD,'unittest',root=tmp) as run:run_confirmation(c,run,LEAD)
                build.assert_not_called()

    def test_frozen_artifact_tampering_is_rejected(self):
        from src.structured_confirmation import validate_config,build_bank,frozen_bank,identity,CHECKPOINT
        from src.serialization import file_hash
        c=validate_config(cfg_small(),LEAD);c['confirmation'].update(preflight_run='pre',smoke_run='sm')
        bank=build_bank(c,set(),CHECKPOINT)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);torch.save(bank,root/'bank.pt');(root/'manifest.jsonl').write_text('fixture')
            m=dict(checkpoint_id=CHECKPOINT,exclusion_manifests={},model_executions=0,bank_sha256=file_hash(root/'bank.pt'),manifest_sha256=file_hash(root/'manifest.jsonl'),bank_identity=identity(bank))
            smoke=dict(fixture_untrained=True,parameter_hash_before='same',parameter_hash_after='same')
            def evidence(_,rid,phase):
                return (root,m,dict(stage='structured_confirmation')) if phase=='preflight' else (root,smoke,dict(stage='smoke'))
            with patch('src.structured_confirmation.evidence',side_effect=evidence):
                self.assertEqual(frozen_bank(c,root,set(),{})['groups'],bank['groups'])
                for file in ('bank.pt','manifest.jsonl'):
                    path=root/file;old=path.read_bytes();path.write_bytes(b'changed')
                    with self.assertRaises(ValueError):frozen_bank(c,root,set(),{})
                    path.write_bytes(old)
                m['bank_identity']='changed'
                with self.assertRaises(ValueError):frozen_bank(c,root,set(),{})

    def test_source_validates_checkpoint_and_archived_bytes(self):
        from src.structured_confirmation import source,SOURCE_RUN,LEGACY_DISPATCH
        from src.serialization import file_hash
        from src.runtime import digest
        c=load_config(ROOT/'configs/structured_confirmation_evaluate.yaml')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'runs'/SOURCE_RUN;(p/'source').mkdir(parents=True);(p/'pilot/checkpoints').mkdir(parents=True)
            (p/'source/numeric.py').write_text('original')
            # Dispatcher hash is pinned separately; exercise the same check with a local fixture.
            (p/'source/dispatch.py').write_text('dispatch');dh=file_hash(p/'source/dispatch.py')
            files={'numeric.py':file_hash(p/'source/numeric.py'),'scripts/run_queue.py':dh}
            (p/'source/scripts').mkdir();(p/'source/scripts/run_queue.py').write_text('dispatch')
            r=dict(status='ok',device='mps',dtype='float32',config_hash=digest(c),source_hash=digest(files),source_files=files)
            cp=dict(source_hash=r['source_hash'],config_hash='resolved',steps=2000,model={'weight':torch.zeros(1)})
            path=p/'pilot/checkpoints/multi-selected.pt';torch.save(cp,path);cpid=file_hash(path)
            selected=dict(train=dict(both_correct_rate=1.),selection_views={v:dict(both_correct_rate=1.) for v in ('original','entity_names','edge_order')},checkpoint_id=cpid)
            m=dict(experiment='structured_pilot_v1',phase='pilot',candidate_gate_passed=True,phases=dict(pilot=dict(selected=selected,resolved_config_hash='resolved')))
            (p/'run.json').write_text(json.dumps(r));(p/'metrics.json').write_text(json.dumps(m));(p/'config.yaml').write_text(yaml.safe_dump(c))
            with patch('src.structured_confirmation.LEGACY_DISPATCH',dh),patch('src.structured_confirmation.CHECKPOINT',cpid),patch('src.structured_confirmation.source_hashes',return_value={'numeric.py':files['numeric.py']}):
                self.assertEqual(source(c,root)['steps'],2000)
                old=path.read_bytes();path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'checkpoint'):source(c,root)
                path.write_bytes(old);(p/'source/numeric.py').write_text('changed')
                with self.assertRaisesRegex(ValueError,'archive'):source(c,root)
