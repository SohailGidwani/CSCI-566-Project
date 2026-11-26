import csv
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class PosterV2Tests(unittest.TestCase):
    def test_builds_three_pages_with_bound_values_and_figure_01_chart(self):
        from pypdf import PdfReader
        from scripts.build_poster_v2 import build_v2
        with tempfile.TemporaryDirectory() as tmp:
            m=build_v2(tmp)
            pages=PdfReader(Path(tmp)/'poster_v2.pdf').pages
            self.assertEqual(len(pages),3)
            self.assertTrue(all([round(float(x)) for x in p.mediabox[2:]]==[1152,720] for p in pages))
        self.assertEqual(m['values']['r_orig']['text'],'400')
        self.assertEqual(m['values']['c_s3_k1']['text'],'24')
        self.assertGreaterEqual(m['min_text_pt'],20)
        with (ROOT/'poster/figures/evidence.csv').open(newline='') as f:
            fig01={(r['pointer'],float(r['value'])) for r in csv.DictReader(f) if r['figure']=='01_graph_generalization'}
        self.assertEqual({(r['pointer'],r['value']) for r in m['chart_values']},fig01)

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
