import unittest

from src.runtime import ROOT


class FinalReportTests(unittest.TestCase):
    """CI has no TeX, bank or traces: check the number binding, the lint and the worked examples' gold answers."""

    def test_values_tex_matches_bound_sources(self):
        from scripts.final_figures import Evidence
        from scripts.final_report import OUT,RUNS,Values,bind
        v=Values(Evidence(ids=RUNS));bind(v)
        self.assertEqual(v.tex(),(OUT/'values.tex').read_text())
        names={r['name'] for r in v.rows}
        for name in ('GSFinTrain','GSFinID','GLFinID','SwapFixedUnchanged','QSSelID','ExHSGold'):
            self.assertIn(name,names)

    def test_manuscript_has_no_unbound_numbers(self):
        from scripts.final_report import TEX,lint
        self.assertEqual(lint(TEX.read_text()),[])

    def test_lint_flags_a_bare_measurement(self):
        from scripts.final_report import lint
        doc='\\begin{document} held-out accuracy was 21.0\\% on 84/400 \\GSFinID{} \\end{document}'
        bad=lint(doc)
        self.assertTrue(any(b.startswith('21.0') for b in bad))
        self.assertTrue(any(b.startswith('84 ') for b in bad))

    def test_percent_rounding_ignores_float32_noise(self):
        from scripts.final_report import pct
        self.assertEqual(pct(0.17749999463558197),'17.8')   # 71/400 stored as float32
        self.assertEqual(pct(73/400),'18.3')
        self.assertEqual(pct(0.1624),'16.2')

    def test_worked_examples_resolve_with_independent_solver(self):
        from scripts.worked_example import check
        check()   # recomputes from bank/traces only where they exist locally


if __name__=='__main__':
    unittest.main()
