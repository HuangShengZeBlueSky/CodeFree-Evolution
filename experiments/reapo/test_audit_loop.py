import json
from pathlib import Path
import tempfile
import unittest

from audit_loop import verify_loop


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class AuditTests(unittest.TestCase):
    def test_epoch_coverage_and_selection_are_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = [f"train-{i}" for i in range(45)]
            val = [f"val-{i}" for i in range(45)]
            batches = [train[i : i + 15] for i in range(0, 45, 15)]
            put(
                root / "plan.json",
                dict(
                    benchmark="aime_2025_agent",
                    model="test",
                    loop_version="2.1",
                    epochs=[batches] * 5,
                    validation=val,
                    skills=dict(monitor="m", attribute="a", revise="r"),
                ),
            )

            def evaluation(label, version, names):
                put(
                    root / "requests" / (label + ".json"),
                    dict(names=names, version=version, repeats=1),
                )
                d = root / "evals" / label
                for n in names:
                    put(
                        d / n / "run_1/results/evaluator.json",
                        dict(datapoint_name=n, score=1),
                    )
                put(d / "audited.json", dict(version=version, correct=[len(names)]))

            evaluation("val-base", "cf-base-val", val)
            for e in range(1, 6):
                for i, b in enumerate(batches, 1):
                    key = f"e{e:02}-b{i:02}"
                    evaluation(key + "-parent", "cf-base-train", b)
                    put(
                        root / "batches" / key / "decision.json",
                        dict(
                            parent="base",
                            discovery=b[:-5],
                            guard=b[-5:],
                            parent_score=15,
                            decision="skip",
                            retained="base",
                        ),
                    )
                put(
                    root / f"epoch-{e}.json",
                    dict(
                        epoch_parent="base",
                        retained="base",
                        val_correct=45,
                        retained_val_correct=45,
                    ),
                )
            put(root / "candidates/base.json", {"solve": "initial"})
            put(
                root / "frozen.json",
                dict(version="base", candidate={"solve": "initial"}),
            )
            put(root / "test.json", dict(version="base"))
            audit = verify_loop(root)
            self.assertEqual(audit["decisions"]["train_positions"], 225)
            self.assertEqual(audit["validation_positions"], 45)
            d = root / "batches/e05-b03/decision.json"
            broken = json.loads(d.read_text())
            broken["retained"] = "e05-b03"
            put(d, broken)
            with self.assertRaisesRegex(ValueError, "retained"):
                verify_loop(root)
