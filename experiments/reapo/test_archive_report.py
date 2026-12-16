import unittest, tempfile
from pathlib import Path
from archive_report import render
from gym_adapter import save


class ReportTest(unittest.TestCase):
    def test_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "cells/hover/status.json", dict(label="<tag>"))
            self.assertIn("&lt;tag&gt;", render(root))
            self.assertEqual(render(root).count("<section>"), 3)

    def test_matched_counts(self):
        from archive_report import verified_scores

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            pick = dict(id="r1", candidate={"solve": "rule"})
            save(p / "frozen.json", pick)
            save(p / "test.json", dict(version="cf-r1-test", correct=[1, 0, 1, 0, 1]))
            for i in range(1, 6):
                save(
                    p / f"evals/test-frozen/t/run_{i}/results/a.json",
                    dict(datapoint_name="t", score=i % 2),
                )
            self.assertEqual(verified_scores(p, ["t"], pick), [3])
            with self.assertRaises(ValueError):
                verified_scores(p, ["t", "missing"], pick)
            with self.assertRaises(ValueError):
                verified_scores(p, ["t"], dict(pick, id="r2"))
