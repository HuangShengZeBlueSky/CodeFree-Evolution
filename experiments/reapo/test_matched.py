import tempfile
import unittest
from pathlib import Path
from gym_adapter import save
from matched import matched_rounds


class MatchedTests(unittest.TestCase):
    def test_early_stop_and_unaccounted_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for i in range(3):
                save(p / "search" / f"round_{i:03}" / "round_stats.json",
                     dict(datapoints=45, runs=[{}], experiment_name=str(i)))
                save(p / "experiments" / str(i) / "run_1/results/a.json", {})
                self.assertEqual(matched_rounds(p / "search", 45), i)
            with self.assertRaises(ValueError):
                matched_rounds(p / "search", 150)
            save(p / "experiments/extra/run_1/results/x.json", {})
            with self.assertRaises(ValueError):
                matched_rounds(p / "search", 45)
