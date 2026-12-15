import unittest
from race import budget, choose
from terra_roles import validate


class Tests(unittest.TestCase):
    def test_budget(self):
        for b, c, max_search in [
            ("aime_2025_agent", 45, 1440),
            ("hotpotqa", 75, 6600),
            ("hover", 75, 6600),
        ]:
            r = budget(b, 2)
            self.assertEqual(
                (r["candidates"], r["train"] + r["validation_ceiling"]), (c, max_search)
            )

    def test_cannot_sacrifice_hidden(self):
        p = dict(a=0, b=0, c=1)
        self.assertIsNone(choose(p, [dict(a=1, b=1, c=0), p], ["c"]))
        self.assertEqual(
            choose(p, [dict(a=1, b=1, c=0), dict(a=1, b=0, c=1)], ["c"]), 1
        )

    def test_three_unique(self):
        p = dict(
            protocol="race",
            parent={"solve": "base"},
            panel={},
            diagnosis={"scope": ["solve"]},
        )
        a = [dict(edits={"solve": t * 40}, reason="r", risk="risk") for t in "abc"]
        validate("revise", dict(proposals=a, reason="why"), p)
        with self.assertRaises(ValueError):
            validate("revise", dict(proposals=[a[0]] * 3, reason="why"), p)


class EndToEnd(unittest.TestCase):
    def test_all_batches_replay_and_holdout(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from gym_adapter import save, load
        from race import worker, board
        import contextlib, io

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = "aime_2025_agent"
            args = SimpleNamespace(output=root, gym=root, workers=2, seed_run=[])
            folder = root / "cells" / b
            save(root / "schedule.json", [b])

            class Fixture:
                def __init__(self, *unused):
                    pass

                def rows(self, split):
                    if split == "test":
                        self.assertFrozen()
                    return {
                        f"{split}{j}": {} for j in range(30 if split == "test" else 45)
                    }

                def assertFrozen(self):
                    assert (folder / "frozen.json").exists()

                def baseline(self):
                    return {"solve": "initial"}

                def register(self, ident, cfg, split):
                    return ident

                def evaluate(self, label, version, names, repeats=1):
                    n = 5 if version == "base" else 7
                    save(
                        folder / "evals" / label / "audited.json",
                        dict(
                            n=len(names),
                            correct=[n] * repeats,
                            version=version,
                            repeats=repeats,
                        ),
                    )
                    return {
                        (k, i): (int(j < n), None)
                        for j, k in enumerate(names)
                        for i in range(1, repeats + 1)
                    }

            def ask(role, location, prompt, packet):
                split = load(location.parent / "split.json")
                self.assertTrue(set(packet["panel"]) <= set(split["discovery"]))
                self.assertFalse(set(packet["panel"]) & set(split["hidden"]))
                keys = list(packet["panel"])
                if role == "monitor":
                    return dict(failures=keys[-2:], controls=keys[:2])
                if role == "attribute":
                    return dict(scope=["solve"])
                return dict(
                    proposals=[
                        dict(edits={"solve": f"new{packet['round']}-{i}"}, reason="r")
                        for i in range(3)
                    ]
                )

            with patch("gym_adapter.Gym", Fixture), patch("paper.preflight"), patch(
                "terra_roles.card", side_effect=lambda x, y: dict(score=y[0])
            ), patch("terra_roles.invoke", side_effect=ask), contextlib.redirect_stdout(
                io.StringIO()
            ):
                worker(args, b)
                worker(args, b)
                board(root)
            self.assertEqual(len(list(folder.glob("batches/*/decision.json"))), 15)
            self.assertEqual(len(list(folder.glob("candidates/*json"))), 46)
            self.assertEqual(load(folder / "test.json")["correct"], [7] * 5)
