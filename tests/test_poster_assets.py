import csv
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class PosterAssetTests(unittest.TestCase):
    def test_operator_example_matches_frozen_tables_and_report_example(self):
        from scripts.poster_assets import operator_example_values
        values=operator_example_values()
        self.assertEqual(values['parallel'],dict(first=4,left=3,inner=5,right=3))
        self.assertEqual(values['sequential'],dict(first=4,left=4,inner=3,right=5))
        report=json.loads((ROOT/'report/illustrative_example.json').read_text())
        for name in ('parallel','sequential'):
            self.assertEqual(values[name]['left'],report['left_fold'][name])
            self.assertEqual(values[name]['right'],report['right_grouping'][name])

    def test_small_text_is_rejected(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from scripts.poster_assets import require_min_font
        fig,ax=plt.subplots(figsize=(4,3));ax.text(.5,.5,'too small',fontsize=10)
        with self.assertRaisesRegex(ValueError,'smaller than'):require_min_font(fig,'fixture',18)
        plt.close(fig)

    def test_text_near_page_edge_is_rejected(self):
        # CI renders text slightly larger than macOS; text must keep a safety margin, not merely fit.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from scripts.poster_assets import EDGE_MARGIN_IN,require_min_font
        fig=plt.figure(figsize=(4,3))
        fig.text(.5,(EDGE_MARGIN_IN/2)/3,'near the bottom edge',fontsize=20,ha='center',va='bottom')
        with self.assertRaisesRegex(ValueError,'from the page edge'):require_min_font(fig,'fixture',18)
        plt.close(fig)

    def test_overview_chart_binds_same_values_as_figure_01_and_check_detects_tampering(self):
        from scripts.poster_assets import build_assets,check
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'overview'
            build_assets(out)
            check(ROOT,out)
            with (out/'evidence.csv').open(newline='') as f:
                ours={(r['pointer'],r['value']) for r in csv.DictReader(f)}
            with (ROOT/'poster/figures/evidence.csv').open(newline='') as f:
                original={(r['pointer'],r['value']) for r in csv.DictReader(f) if r['figure']=='01_graph_generalization'}
            self.assertEqual(ours,original)
            self.assertNotIn(b'\r',(out/'evidence.csv').read_bytes())
            png=out/'overview_graph_result.png'
            png.write_bytes(png.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'output changed'):check(ROOT,out)


if __name__=='__main__':
    unittest.main()
