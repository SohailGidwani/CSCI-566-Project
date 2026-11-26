import csv
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class PosterV2Tests(unittest.TestCase):
    def test_builds_five_pages_with_bound_values_and_depth_chart(self):
        from scripts.build_poster import pdf_page_sizes
        from scripts.build_poster_v2 import RUNS,build_v2,dig
        with tempfile.TemporaryDirectory() as tmp:
            m=build_v2(tmp)
            self.assertEqual(pdf_page_sizes(Path(tmp)/'poster_v2.pdf'),[(1152.0,720.0)]*5)
        self.assertEqual(m['values']['r_orig']['text'],'400')
        self.assertEqual(m['values']['d1_s3']['text'],'24')
        self.assertEqual(m['values']['q_fixed']['text'],'391')
        self.assertGreaterEqual(m['min_text_pt'],20)
        metrics=json.loads((ROOT/f'runs/{RUNS["graph"]}/metrics.json').read_text())
        page1={r['pointer'] for r in m['chart_values'] if r['chart']=='page1'}
        want={f'/conditions/{c}/final/{s}/by_depth/{d}/loops/8/accuracy' for c in ('parallel','sequential') for s in ('train','validation_id') for d in '1234'}
        self.assertTrue(want<=page1)
        for r in m['chart_values']:
            self.assertEqual(dig(metrics,r['pointer'].strip('/').split('/')),r['value'])

    def test_colliding_text_is_rejected(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from scripts.build_poster_v2 import BG,CREAM,audit_text
        fig=plt.figure(figsize=(16,10));fig.patch.set_facecolor(BG)
        fig.text(.3,.5,'first label',fontsize=22,color=CREAM);fig.text(.31,.5,'second label',fontsize=22,color=CREAM)
        with self.assertRaisesRegex(ValueError,'overlaps'):audit_text(fig,'fixture')
        plt.close(fig)

    def test_unknown_placeholder_is_rejected(self):
        import yaml
        from scripts.build_poster_v2 import RUNS,fill
        from scripts.final_figures import Evidence
        spec=yaml.safe_load((ROOT/'poster/poster_v2_text.yaml').read_text())
        bad=json.loads(json.dumps(spec).replace('{{r_names}}','{{typo}}'))
        with self.assertRaisesRegex(ValueError,'Placeholder mismatch'):fill(bad,Evidence(ROOT,RUNS))


if __name__=='__main__':
    unittest.main()
