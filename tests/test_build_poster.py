import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class PosterBuildTests(unittest.TestCase):
    def test_real_poster_builds_one_page_with_bound_values(self):
        from scripts.build_poster import build
        with tempfile.TemporaryDirectory() as tmp:
            m=build(tmp)
            from pypdf import PdfReader
            pages=PdfReader(Path(tmp)/'poster.pdf').pages
            self.assertEqual(len(pages),1)
            self.assertEqual([round(float(x)) for x in pages[0].mediabox[2:]],[1152,720])
        self.assertEqual(m['values']['r_orig']['text'],'400')
        self.assertEqual(m['values']['c_sel_step']['text'],'250')
        self.assertGreaterEqual(m['min_text_pt'],20)
        self.assertTrue(all(i['scale']==1.0 for i in m['images']))
        self.assertLessEqual(m['body_words'],100)

    def test_overflow_and_small_text_are_rejected(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from scripts.build_poster import Layout
        fig=plt.figure(figsize=(16,10));lay=Layout(fig)
        with self.assertRaisesRegex(ValueError,'overflows'):lay.block('x',[['word '*80]],box=(0,0,4,.5),size=22)
        with self.assertRaisesRegex(ValueError,'below'):lay.block('y',[['hi']],box=(0,0,4,1),size=14)
        with self.assertRaisesRegex(ValueError,'one line'):lay.block('z',[['word '*40]],box=(0,0,4,1),size=22,single=True)
        plt.close(fig)

    def test_low_contrast_text_is_rejected(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from scripts.build_poster import Layout,contrast
        self.assertAlmostEqual(contrast('#FFFFFF','#000000'),21,places=2)
        fig=plt.figure(figsize=(16,10))
        lay=Layout(fig,styles={'plain':dict(color='#3A3936')},bg='#1D1C1A')
        with self.assertRaisesRegex(ValueError,'contrast'):lay.block('dim',[['hard to read']],box=(0,0,8,1),size=22)
        plt.close(fig)

    def test_unknown_or_missing_placeholder_is_rejected(self):
        import yaml
        from scripts.build_poster import fill
        from scripts.final_figures import Evidence
        from scripts.build_poster import RUNS
        spec=yaml.safe_load((ROOT/'poster/poster_text.yaml').read_text())
        bad=json.loads(json.dumps(spec).replace('{{r_orig}}','{{typo}}'))
        with self.assertRaisesRegex(ValueError,'Placeholder mismatch'):fill(bad,Evidence(ROOT,RUNS))


if __name__=='__main__':
    unittest.main()
