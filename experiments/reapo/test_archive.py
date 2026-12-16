from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
import io, contextlib
from archive_search import optimize, rank, donor, crossover, category
from gym_adapter import save, load


class ArchiveTests(TestCase):
    def test_complementarity(self):
        a = {
            k: dict(cfg=dict(x=k, y=k), hits=dict(enumerate(v)), runs=1)
            for k, v in {
                "winner": [1, 1, 1, 0],
                "near": [1, 1, 0, 0],
                "other": [0, 0, 0, 1],
            }.items()
        }
        self.assertEqual(rank(a)[0], "winner")
        self.assertEqual(donor(a, "winner"), "other")
        self.assertEqual(
            crossover(a, "winner", "other", ["y", "x"]), dict(x="winner", y="other")
        )
        self.assertIsNone(crossover(a, "winner", "other", ["x"]))

    def test_diagnostic(self):
        c = dict(
            score=0,
            actual={"answer": "A longer correct answer"},
            expected={"answer": "correct"},
            stage_outputs_in_order=[],
        )
        self.assertEqual(category("hotpotqa", c), "answer_contains_gold")
        c["actual"]["answer"] = "maybe"
        self.assertEqual(category("hotpotqa", c), "span_unobserved_in_summary_excerpt")

    def test_all_rounds(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []
            events = []

            class Fake:
                out = root

                def baseline(self):
                    return {"solve": "base"}

                def rows(self, split):
                    if split == "test":
                        assert (root / "frozen.json").is_file()
                    return {
                        split + str(i): {} for i in range(30 if split == "test" else 45)
                    }

                def register(self, i, cfg, split):
                    return i

                def evaluate(self, label, ident, rows, reps):
                    events.append((label, reps))
                    correct = 21 if ident == "base" else 23
                    save(
                        root / "evals" / label / "audited.json",
                        dict(correct=[correct] * reps),
                    )
                    return {
                        (q, j): (int(i < correct), None)
                        for i, q in enumerate(rows)
                        for j in range(1, reps + 1)
                    }

            def role(k, f, s, p):
                calls.append(k)
                self.assertTrue(all(t.startswith("train") for t in p["panel"]))
                if k == "monitor":
                    return dict(failures=["train24"], controls=["train5"])
                if k == "attribute":
                    return dict(scope=["solve"])
                return {
                    "proposals": [
                        dict(edits={"solve": str(i) + str(p["round"])}, reason="r")
                        for i in range(3)
                    ]
                }

            def select(rows, a, p, d, step, b):
                return {
                    k: {"score": int(k == "train5")} for k in ["train5", "train24"]
                }, {}

            with patch("archive_search.sample", side_effect=select), patch(
                "archive_search.invoke", side_effect=role
            ), contextlib.redirect_stdout(io.StringIO()):
                optimize(root, Fake(), "aime_2025_agent")
            self.assertEqual(len(calls), 15)
            self.assertEqual(
                sum(n for name, n in events if name.startswith("train")), 20
            )
            self.assertEqual(
                sum(n for name, n in events if name.startswith(("val", "confirm"))), 18
            )
            self.assertEqual(events[-1], ("test-frozen", 5))
