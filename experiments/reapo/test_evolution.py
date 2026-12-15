import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from gym_adapter import save, load
from loop import evolve, role_input, training_contrasts
from terra_roles import panel, invoke, OPT, validate, skills
from paper_board import build, attach_reference


class EvolutionTests(unittest.TestCase):
    def test_comparison_follows_winner_after_both_accept_and_reject(self):
        names = [f"t{i}" for i in range(8)]
        inputs = {}
        decisions = []

        def measure(version, candidate):
            n = {"base": 3, "r1": 4, "r2": 2, "r3": 4}[version]
            return {(k, 1): (int(i < n), version) for i, k in enumerate(names)}

        def sample(records, step, previous):
            with patch(
                "terra_roles.card",
                side_effect=lambda r, s: dict(
                    inputs=r,
                    score=s[0],
                    actual={"answer": s[1]},
                    stage_outputs_in_order=[s[1]],
                ),
            ):
                return panel(
                    {k: k for k in names}, records, step, previous, paired=True
                )

        def ask(i, kind, p):
            inputs[i, kind] = p
            if kind == "monitor":
                return dict(failures=["t5", "t6", "t7"], controls=["t0", "t1"])
            if kind == "attribute":
                return dict(cases=["t5", "t6"], prediction="predict")
            return dict(edits={"solve": str(i)}, reason="r", risk="control")

        def observe(i, name, x):
            if name == "decision":
                decisions.append(x)

        evolve(
            {},
            {"solve": "base"},
            names,
            measure,
            sample,
            ask,
            observe,
            protocol="paired",
            rounds=3,
        )
        self.assertEqual([x["accepted"] for x in decisions], [True, False, False])
        for step, other in [(2, "base"), (3, "r2")]:
            compact = inputs[step, "monitor"]["panel"]["t5"]
            self.assertNotIn("stage_outputs_in_order", compact)
            self.assertEqual(set(compact["comparison"]), {"score", "version"})
            for role in ["attribute", "revise"]:
                ctx = inputs[step, role]
                self.assertEqual(ctx["parent_version"], "r1")
                self.assertEqual(set(ctx["panel"]), {"t0", "t1", "t5", "t6", "t7"})
                card = ctx["panel"]["t5"]
                self.assertEqual(card["actual"]["answer"], "r1")
                self.assertEqual(card["comparison"]["actual"]["answer"], other)
                self.assertEqual(card["comparison"]["version"], other)
        self.assertEqual(len(inputs[1, "monitor"]["history"]), 0)

    def test_stable_cases_survive_high_turnover(self):
        rows = {str(i): {} for i in range(60)}
        first = {(k, 1): (int(int(k) >= 30), None) for k in rows}
        other = {(k, 1): (int(int(k) % 30 < 15), None) for k in rows}
        self.assertEqual(
            training_contrasts(first, other),
            dict(parent_only=15, other_only=15, both_correct=15, both_wrong=15),
        )
        with patch(
            "terra_roles.card",
            side_effect=lambda r, s: dict(
                score=s[0], actual={}, stage_outputs_in_order=[]
            ),
        ):
            picked = panel(rows, first, 3, other, paired=True)
        self.assertEqual(len(picked), 18)
        self.assertEqual(
            sum(c["score"] == c["comparison"]["score"] for c in picked.values()), 6
        )
        self.assertEqual(training_contrasts(first, None), {})

    def test_reference_is_a_verified_display_projection(self):
        with TemporaryDirectory() as d:
            r = Path(d) / "one"
            out = Path(d) / "two"
            row = dict(
                bench="hover",
                method="codefree-terra",
                status="verified",
                total=1500,
                correct=750,
                repeat=[150] * 5,
                protocol="terra-1",
                selected="r1",
                proposals=5,
                private="do not copy",
            )
            save(r / "results/scores.json", [row])
            cell = dict(
                benchmark="hover",
                method="codefree-terra",
                verified=True,
                panels={"test-frozen": dict(correct=[150] * 5, positions=1500)},
            )
            save(r / "results/audit.json", dict(cells=[cell]))
            attach_reference(out, r)
            self.assertNotIn("private", load(out / "reference-scores.json")[0])
            save(r / "results/scores.json", [dict(row, correct=751)])
            with self.assertRaises(ValueError):
                attach_reference(out, r)

    def test_training_scope_fails_before_any_role(self):
        def fail(*a):
            self.fail("No role or proposal may run")

        with self.assertRaisesRegex(ValueError, "training evaluation"):
            evolve(
                {}, {}, ["train"], lambda *a: {("test", 1): (1, None)}, fail, fail, fail
            )
        with self.assertRaisesRegex(ValueError, "Contrast"):
            panel(
                {"x": {}}, {("x", 1): (1, None)}, 1, {("y", 1): (0, None)}, paired=True
            )

    def test_replay_detects_modified_reply_request_and_handoff(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = {"parent": {"solve": "base"}, "panel": {}}
            v = dict(failures=[], controls=[], priority=["solve"], reason="empty")
            from terra_roles import messages_for

            messages = messages_for("task", p)
            save(d / "input.json", messages)
            req = d / "call-1/request.json"
            save(
                req,
                dict(
                    model=OPT,
                    messages=messages,
                    temperature=0,
                    response_format={"type": "json_object"},
                ),
            )
            res = d / "call-1/response.json"
            save(
                res,
                dict(model=OPT, choices=[dict(message=dict(content=json.dumps(v)))]),
            )
            save(d / "result.json", v)

            def replay():
                return invoke("monitor", d, "task", p, offline=True)

            self.assertEqual(replay(), v)
            for f, key in [
                (req, "model"),
                (res, "model"),
                (d / "result.json", "reason"),
            ]:
                orig = load(f)
                save(f, {**orig, key: "changed"})
                with self.assertRaises(ValueError):
                    replay()
                save(f, orig)
            res.unlink()
            with self.assertRaisesRegex(ValueError, "Missing saved"):
                replay()
            self.assertFalse(res.exists())

    def test_paired_limits_apply_without_affecting_historical_runs(self):
        p = dict(
            parent={"solve": "v"},
            panel={f"n{i}": {"score": int(i > 5)} for i in range(9)},
        )
        result = dict(
            failures=[f"n{i}" for i in range(6)],
            controls=["n6", "n7"],
            priority=["solve"],
            reason="mixed",
        )
        self.assertEqual(validate("monitor", result, p), result)
        with self.assertRaisesRegex(ValueError, "at most"):
            validate("monitor", result, dict(p, protocol="paired"))

    def test_invalid_role_and_prompt_packs(self):
        self.assertEqual(set(skills("paired")), {"monitor", "attribute", "revise"})
        self.assertNotEqual(skills("terra-1"), skills("paired"))
        with self.assertRaises(ValueError):
            validate("unknown", {"reason": "x"}, {"parent": {}})
        with self.assertRaises(ValueError):
            role_input("monitor", {}, "typo")

    def test_partial_reapo_is_not_labeled_as_five_proposals(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = "hover"
            save(root / "schedule.json", {b: ["reapo-terra", "reapo-terra-val"]})
            for i in range(2):
                save(
                    root
                    / "search"
                    / b
                    / "gym/tmp_react_optimizer_fixture"
                    / f"round_{i:03}"
                    / "round_stats.json",
                    {"score": 0.4},
                )
            for row in build(root):
                self.assertEqual(row["proposals"], 1)
                self.assertEqual(row["training_positions"], 300)
                self.assertIsNone(row["score"])
