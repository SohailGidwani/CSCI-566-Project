import json
from pathlib import Path
import tempfile
import unittest


class FinalFigureTests(unittest.TestCase):
    def test_export_uses_lf_and_check_rejects_crlf(self):
        import csv
        import io
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.final_figures import Evidence,check,sha,write_outputs
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'poster/figures';out.mkdir(parents=True)
            p=root/'runs/fixture';p.mkdir(parents=True)
            (p/'metrics.json').write_text('{"accuracy":0.5}')
            e=Evidence(root,{})
            e.records=[dict(figure='fixture',series='label, with comma',file='runs/fixture/metrics.json',pointer='/accuracy',kind='copied',value=.5,formula='')]
            run=SimpleNamespace(run_id='fixture',record={'commit_sha':'fixture'},metrics={})
            with patch('scripts.final_figures.ROOT',root):write_outputs(e,[],out,run)
            raw=(out/'evidence.csv').read_bytes()
            self.assertNotIn(b'\r',raw)
            self.assertEqual(list(csv.DictReader(io.StringIO(raw.decode())))[0]['series'],'label, with comma')
            check(root,out)
            (out/'evidence.csv').write_bytes(raw.replace(b'\n',b'\r\n'))
            manifest=json.loads((out/'source_manifest.json').read_text())
            manifest['outputs']['evidence.csv']=sha(out/'evidence.csv')
            (out/'source_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'LF line endings'):check(root,out)

    def test_source_values_bind_counts_and_provenance(self):
        from scripts.final_figures import Evidence
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rid='fixture';p=root/'runs'/rid;p.mkdir(parents=True)
            (root/'notes/runs').mkdir(parents=True)
            m={'accuracy':.5,'correct':2,'examples':4}
            (p/'metrics.json').write_text(json.dumps(m));(p/'run.json').write_text(json.dumps({'status':'ok'}))
            (root/f'notes/runs/{rid}.md').write_text('```json\n'+json.dumps(m)+'\n```')
            e=Evidence(root,{'fixture':rid})
            self.assertEqual(e.accuracy('fig','series','fixture',('accuracy',),('correct',),('examples',)),.5)
            self.assertEqual(e.records[0]['pointer'],'/accuracy')
            self.assertIn('runs/fixture/metrics.json',e.sources)
            with self.assertRaises((KeyError,ValueError)):e.number('fig','bad','fixture',('absent',))

    def test_inconsistent_denominator_and_note_are_rejected(self):
        from scripts.final_figures import Evidence
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'runs/x';p.mkdir(parents=True);(root/'notes/runs').mkdir(parents=True)
            m={'accuracy':.9,'correct':2,'examples':4}
            (p/'metrics.json').write_text(json.dumps(m));(p/'run.json').write_text('{"status":"ok"}')
            note=root/'notes/runs/x.md';note.write_text('```json\n'+json.dumps(m)+'\n```')
            e=Evidence(root,{'x':'x'})
            with self.assertRaisesRegex(ValueError,'denominator'):e.accuracy('f','s','x',('accuracy',),('correct',),('examples',))
            note.write_text('```json\n{}\n```')
            with self.assertRaisesRegex(ValueError,'note'):Evidence(root,{'x':'x'}).read('x')
