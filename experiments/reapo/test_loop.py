"""Regression checks for coverage, evidence isolation and validation selection."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gym_adapter import load
from roles import original_excerpts
from run import decide, rolling, schedule


class LoopTests(unittest.TestCase):
    def test_reviser_gets_original_targets_and_controls(self):
        cards = {
            "failed": dict(
                inputs={"question": "who?"},
                expected={"answer": "A", "reasoning": "private solution"},
                actual={"answer": "B", "reasoning": "long"},
                score=0,
            ),
            "passed": dict(
                inputs={"claim": "x"},
                expected={"gold_titles": ["T"]},
                actual={"retrieved_docs": ["T | passage"]},
                score=1,
            ),
            "unused": dict(),
        }
        pack = original_excerpts(cards, dict(failures=["failed"], controls=["passed"]))
        self.assertEqual(set(pack), {"failed", "passed"})
        self.assertEqual(
            (pack["failed"]["reference"], pack["failed"]["prediction"]), ("A", "B")
        )
        self.assertEqual(pack["passed"]["prediction"], ["T"])
        self.assertNotIn("private solution", str(pack))

    def test_schedule(self):
        for n, size in ((150, 30), (45, 15)):
            names = [str(i) for i in range(n)]
            epochs = schedule(names, size, 41)
            self.assertEqual(epochs, schedule(list(reversed(names)), size, 41))
            for epoch in epochs:
                self.assertCountEqual([q for batch in epoch for q in batch], names)
                self.assertTrue(all(len(b) == size for b in epoch))
            self.assertNotEqual(epochs[0], epochs[1])

    def test_win_on_cited_cases_alone_does_not_promote(self):
        row = lambda value: (value, None)
        before = {(n, 1): row(v) for n, v in zip("abcd", [0, 0, 1, 0])}
        after = dict(before)
        after["a", 1] = row(1)
        report = {"failures": ["a", "b"], "controls": ["c"]}
        self.assertFalse(all(decide(before, after, ["d"], report).values()))
        after["d", 1] = row(1)
        self.assertTrue(all(decide(before, after, ["d"], report).values()))
        after["c", 1] = row(0)
        self.assertFalse(all(decide(before, after, ["d"], report).values()))

    def test_validation_tie_keeps_baseline_and_test_is_sealed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)

            class FakeGym:
                bench = "aime_2025_agent"

                def __init__(self):
                    self.out = out

                def rows(self, split):
                    if split == "test":
                        self_assert((out / "frozen.json").is_file())
                    return {
                        split + str(i): {
                            "inputs": {"problem": "Q"},
                            "evaluationCriterias": {
                                "m": {"expectedOutput": {"answer": 1}}
                            },
                        }
                        for i in range(6)
                    }

                def baseline(self):
                    return {"solve": "parent"}

                def register(self, ident, prompts, split):
                    return ident

                def evaluate(self, label, ident, names, repeats=1):
                    x = {}
                    for i, n in enumerate(names):
                        path = out / (n + ".json")
                        path.write_text('{"agent_output":{"answer":"0"}}')
                        value = int(("train" in n and ident != "base") or i == 0)
                        x.update({(n, k): (value, path) for k in range(1, repeats + 1)})
                    return x

            self_assert = self.assertTrue

            def fake_role(
                kind, folder, skill, parent, cards, paths, history, diagnosis=None
            ):
                self.assertEqual(len(cards), 4)
                self.assertTrue(all(n.startswith("train") for n in cards))
                names = list(cards)
                if kind == "attribute":
                    return dict(
                        action="edit",
                        reason="recurring failure",
                        failures=names[1:3],
                        controls=names[:1],
                        scope=["solve"],
                    )
                return dict(
                    action="edit",
                    reason="use rule",
                    edits=[dict(module="solve", instruction="replacement")],
                )

            args = SimpleNamespace(seed=41, batch_size=6, train_only=False)
            skills = {k: k for k in ("attribute", "revise", "monitor")}
            with patch("run.role", side_effect=fake_role) as actor:
                rolling(FakeGym(), args, skills)
                self.assertEqual(actor.call_count, 10)
            self.assertEqual(load(out / "frozen.json")["version"], "base")
            for d in out.glob("batches/*/decision.json"):
                r = load(d)
                self.assertEqual(r["parent"], "base")
                self.assertEqual(r["decision"], "promote")
            self.assertEqual(load(out / "test.json")["repeats"], 5)
            with patch("run.role", side_effect=AssertionError("duplicate model call")):
                rolling(FakeGym(), args, skills)


if __name__ == "__main__":
    unittest.main()
