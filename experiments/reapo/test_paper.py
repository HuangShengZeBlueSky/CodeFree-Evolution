"""Deterministic fixture for the entire five-proposal protocol and export."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from gym_adapter import save, load, bind
from paper import plan
from study import BENCH
from terra import train, finish, shortlist, choose, strategy, OURS
from terra_roles import validate, OPT, invoke
from paper_board import publish
from paper_audit import check_panel
from study import MODEL


class Fixture:
    bench = "aime_2025_agent"

    def __init__(self, out):
        self.out = out
        self.events = []

    def baseline(self):
        return {"solve": "base"}

    def rows(self, split):
        if split == "test":
            assert (self.out / "frozen.json").is_file()
        return {
            split + str(i): dict(inputs=dict(problem=str(i)))
            for i in range(30 if split == "test" else 45)
        }

    def register(self, name, cfg, split):
        return f"cf-{name}-{split}"

    def evaluate(self, label, version, rows, repeats=1):
        split, id_ = label.split("-")
        count = {
            "train": {"base": 20, "r1": 24, "r2": 22, "r3": 24, "r4": 28, "r5": 26},
            "val": {"base": 20, "r4": 23, "r5": 27},
            "test": {"frozen": 17},
        }[split][id_]
        self.events.append((label, version, len(rows), repeats))
        save(
            self.out / "evals" / label / "audited.json",
            dict(
                n=len(rows), correct=[count] * repeats, version=version, repeats=repeats
            ),
        )
        return {
            (k, i): (int(j < count), None)
            for i in range(1, repeats + 1)
            for j, k in enumerate(rows)
        }


class TestTerra(unittest.TestCase):
    def test_recheck_rejects_missing_or_swapped_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save(
                folder / "audited.json",
                dict(n=1, repeats=2, correct=[1, 0], version="v"),
            )
            save(
                folder / "final_score_per_agent.json",
                {
                    MODEL: {
                        "hover__v": {
                            "all_data": dict(
                                runs_mean=0.5, runs={"run_1": 1, "run_2": 0}
                            )
                        }
                    }
                },
            )
            a = folder / "t/run_1/results/r.json"
            b = folder / "t/run_2/results/r.json"
            save(a, dict(datapoint_name="x", score=1))
            with self.assertRaises(ValueError):
                check_panel(folder, ["x"], 2, "v", "hover")
            save(b, dict(datapoint_name="x", score=0))
            receipt, _ = check_panel(folder, ["x"], 2, "v", "hover")
            self.assertEqual(receipt["correct"], [1, 0])
            save(a, dict(datapoint_name="x", score=0))
            save(b, dict(datapoint_name="x", score=1))
            with self.assertRaises(ValueError):
                check_panel(folder, ["x"], 2, "v", "hover")

    def test_schedule(self):
        self.assertEqual(sum(map(len, plan(BENCH, "all").values())), 26)
        self.assertEqual(sum(map(len, plan(BENCH, "baselines").values())), 17)
        self.assertEqual(sum(map(len, plan(BENCH, "ours").values())), 3)

    def test_plateau(self):
        self.assertIn("plateau", strategy(4, [{"accepted": False}] * 2))
        self.assertEqual(
            choose([dict(val_correct=22, round=4), dict(val_correct=22, round=0)])[
                "round"
            ],
            0,
        )
        rows = [dict(round=i, correct=i, candidate=c) for i, c in enumerate("abbc")]
        self.assertEqual([r["round"] for r in shortlist(rows)], [0, 3, 2])

    def test_coverage_and_handoff(self):
        panel = {f"k{i}": {"score": i % 2} for i in range(8)}
        packet = {"round": 1, "parent": {"s": "s", "q": "q"}, "panel": panel}
        v = dict(
            failures=["k0", "k2", "k4"],
            controls=["k1", "k3"],
            priority=["q"],
            reason="e",
        )
        packet["monitor"] = validate("monitor", v, packet)
        with self.assertRaises(ValueError):
            validate("monitor", dict(v, controls=[]), packet)
        with self.assertRaises(ValueError):
            validate("monitor", dict(v, controls=["k2", "k3"]), packet)
        dx = dict(
            mechanism="x",
            alternative="z",
            prediction="a",
            falsifier="b",
            reason="c",
            cases=["k0", "k4"],
            scope=["s"],
        )
        with self.assertRaises(ValueError):
            validate("attribute", dx, packet)
        packet["diagnosis"] = validate("attribute", dict(dx, scope=["q", "s"]), packet)
        with self.assertRaises(ValueError):
            validate("revise", dict(reason="x", risk="y", edits={"s": "test"}), packet)

    def test_resume_and_model_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)
            p = {"parent": {"solve": "simple"}, "panel": {}}
            args = ("monitor", f, "test", p)
            value = dict(failures=[], controls=[], priority=["solve"], reason="empty")

            def item(content, model=OPT):
                return SimpleNamespace(
                    model_dump=lambda **kw: dict(
                        model=model, choices=[dict(message=dict(content=content))]
                    )
                )

            with patch("openai.OpenAI") as api:
                create = api.return_value.chat.completions.create
                create.side_effect = [item("malformed"), item(json.dumps(value))]
                self.assertEqual(invoke(*args), value)
                self.assertEqual(invoke(*args), value)
                self.assertEqual(create.call_count, 2)
                with self.assertRaises(ValueError):
                    invoke("monitor", f, "changed", p)
                create.side_effect = [item("{}", model="other")]
                with self.assertRaisesRegex(ValueError, "Unexpected optimizer"):
                    invoke("monitor", f / "wrong", "test", p)

    def test_five_proposals_no_test_leak_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            g = Fixture(root / "cells" / Fixture.bench / OURS)
            packets = []

            def fake(kind, folder, skill, packet):
                packets.append(json.dumps(packet))
                assert all(k.startswith("train") for k in packet["panel"])
                if kind == "monitor":
                    return {"controls": ["train0"]}
                if kind == "attribute":
                    return dict(prediction="p", cases=["train29"])
                return dict(
                    edits={"solve": "instruction " + str(packet["round"])},
                    reason="r",
                    risk="v",
                )

            with patch("terra.invoke", side_effect=fake), patch(
                "terra_roles.card", side_effect=lambda r, s: {"score": s[0]}
            ):
                rows = train(g)
                self.assertEqual(len(packets), 15)
                self.assertEqual(len(g.events), 6)
                self.assertEqual(
                    load(g.out / "rounds/r4/decision.json")["parent"], "r1"
                )
                finish(g, rows, OURS)
            self.assertEqual(load(g.out / "frozen.json")["id"], "r5")
            self.assertEqual(g.events[-1], ("test-frozen", "cf-r5-test", 30, 5))
            self.assertEqual(len(g.events), 10)
            save(root / "schedule.json", {g.bench: [OURS]})
            save(g.out / "state.json", dict(status="verified"))
            publish(root)
            self.assertEqual(load(root / "results/scores.json")[0]["correct"], 85)
            with self.assertRaises(ValueError):
                bind(g.out / "frozen.json", {"id": "r4"})


if __name__ == "__main__":
    unittest.main()
