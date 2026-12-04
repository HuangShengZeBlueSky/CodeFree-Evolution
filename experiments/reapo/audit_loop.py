"""Independently reconstruct a published three-Skill run from its saved decisions."""

from collections import Counter
import json
from pathlib import Path
from study import BENCH


def read(p):
    return json.loads(p.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def certified_batch(cell, label, version, names):
    folder = cell / "evals" / label
    request = read(cell / "requests" / (label + ".json"))
    check(
        request["names"] == names
        and request["version"] == version
        and request["repeats"] == 1,
        f"Wrong request: {label}",
    )
    scores = {}
    for f in folder.glob("**/run_1/results/*.json"):
        x = read(f)
        name = x["datapoint_name"]
        check(name not in scores and x["score"] in (0, 1), f"Invalid score: {f}")
        scores[name] = int(x["score"])
    a = read(folder / "audited.json")
    check(
        scores.keys() == set(names)
        and a["correct"] == [sum(scores.values())]
        and a["version"] == version,
        f"Wrong parent or coverage: {label}",
    )
    return scores


def verify_loop(cell):
    cell = Path(cell)
    plan = read(cell / "plan.json")
    bench = plan["benchmark"]
    n, nval, _ = BENCH[bench]
    epochs = plan["epochs"]
    check(
        len(epochs) == 5 and len(plan["validation"]) == nval, "Unexpected split sizes"
    )
    check(
        set(plan["skills"]) == {"monitor", "attribute", "revise"},
        "Unexpected skill roles",
    )
    train_names = {q for batch in epochs[0] for q in batch}
    check(len(train_names) == n, "Wrong training size")
    best = "base"
    val_versions = {}

    def validation(ident):
        if ident not in val_versions:
            scores = certified_batch(
                cell, "val-" + ident, "cf-" + ident + "-val", plan["validation"]
            )
            val_versions[ident] = sum(scores.values())
        return val_versions[ident]

    validation(best)
    totals = Counter()
    history = []
    for e, batches in enumerate(epochs, 1):
        names = [q for batch in batches for q in batch]
        check(len(names) == n and set(names) == train_names, f"Epoch {e} coverage")
        parent = best
        for i, names in enumerate(batches, 1):
            label = f"e{e:02}-b{i:02}"
            rd = cell / "batches" / label
            d = read(rd / "decision.json")
            guard = d["guard"]
            check(
                d["parent"] == parent and d["discovery"] + guard == names,
                f"Invalid split or lineage: {label}",
            )
            before = certified_batch(
                cell, label + "-parent", f"cf-{parent}-train", names
            )
            check(
                sum(before.values()) == d["parent_score"],
                f"Incorrect parent score: {label}",
            )
            totals["train_positions"] += len(names)
            child = d.get("candidate")
            if child:
                diag = read(rd / "attribute/result.json")
                attached = read(rd / "revise/original_case_evidence.json")
                failures, controls = set(diag["failures"]), set(diag["controls"])
                check(
                    len(failures) >= 2
                    and set(attached) == failures | controls
                    and set(attached) <= set(d["discovery"]),
                    f"Evidence visibility: {label}",
                )
                check(
                    all(before[q] == 0 for q in failures)
                    and all(before[q] == 1 for q in controls),
                    f"Evidence labels: {label}",
                )
                after = certified_batch(
                    cell, label + "-candidate", f"cf-{child}-train", names
                )
                totals["train_positions"] += len(names)
                checks = dict(
                    repaired_evidence=any(after[q] for q in failures),
                    preserved_controls=all(after[q] for q in controls),
                    improved_guard=sum(after[q] for q in guard)
                    > sum(before[q] for q in guard),
                    preserved_batch=sum(after.values()) >= sum(before.values()),
                )
                verdict = "promote" if all(checks.values()) else "reject"
                check(
                    d["checks"] == checks
                    and d["decision"] == verdict
                    and d["candidate_score"] == sum(after.values()),
                    f"Promotion mismatch: {label}",
                )
                if verdict == "promote":
                    parent = child
            else:
                check(d["decision"] == "skip", f"Missing candidate: {label}")
            check(d["retained"] == parent, f"Wrong retained version: {label}")
            totals[d["decision"]] += 1
        if validation(parent) > validation(best):
            best = parent
        ep = read(cell / f"epoch-{e}.json")
        check(
            ep["epoch_parent"] == parent
            and ep["val_correct"] == validation(parent)
            and ep["retained"] == best
            and ep["retained_val_correct"] == validation(best),
            f"Validation selection: epoch {e}",
        )
        history.append(ep)
    frozen = read(cell / "frozen.json")
    test = read(cell / "test.json")
    check(
        frozen["version"] == test["version"] == best
        and frozen["candidate"] == read(cell / "candidates" / (best + ".json")),
        "Frozen candidate mismatch",
    )
    return dict(
        benchmark=bench,
        loop_version=plan["loop_version"],
        model=plan["model"],
        epochs=history,
        decisions=dict(totals),
        validation_positions=nval * len(val_versions),
        selected=best,
        validation_correct=validation(best),
        test=test,
    )
