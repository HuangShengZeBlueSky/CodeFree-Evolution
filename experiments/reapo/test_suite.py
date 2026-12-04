"""Check command-line plans and report integrity without a model or upstream installation."""

import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from study import HERE, methods
from suite import export


class SuiteTests(unittest.TestCase):
    def plan(self, *args):
        return json.loads(
            subprocess.check_output(
                [HERE.parents[1] / "codefree", *args, "--plan"], text=True
            )
        )

    def test_default_commands(self):
        self.assertEqual(sum(map(len, self.plan("compare")["benchmarks"].values())), 17)
        self.assertEqual(self.plan("evolve")["epochs"], 5)
        x = self.plan(
            "compare",
            "--bench",
            "aime_2025_agent",
            "--method",
            "gepa-merge__gpt-4.1-mini-test",
        )
        self.assertEqual(
            x["benchmarks"]["aime_2025_agent"], [methods("aime_2025_agent")[3]]
        )
        self.assertEqual(sum(map(len, self.plan("all")["benchmarks"].values())), 26)

    def test_export_checks_coverage_and_keeps_pending_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version = "reapo__gpt-4.1-mini-test"
            audit = (
                root
                / "cells"
                / "aime_2025_agent"
                / version
                / "evals"
                / ("published-" + version)
                / "audited.json"
            )
            audit.parent.mkdir(parents=True)
            data = dict(version=version, n=30, repeats=5, correct=[14, 14, 14, 18, 16])
            audit.write_text(json.dumps(data))
            rows = export(root)
            done = [r for r in rows if r["status"] == "verified"]
            self.assertEqual(len(done), 1)
            self.assertEqual(done[0]["correct"], 76)
            self.assertTrue(
                all(r["score_percent"] is None for r in rows if r not in done)
            )
            self.assertEqual(
                (root / "results/index.html").read_text().count("<table>"), 3
            )
            with (root / "results/aime_2025_agent/leaderboard.csv").open() as f:
                self.assertIn(
                    "50.6667", [r["score_percent"] for r in csv.DictReader(f)]
                )
            audit.write_text(json.dumps(dict(data, n=29)))
            with self.assertRaises(ValueError):
                export(root)


if __name__ == "__main__":
    unittest.main()
