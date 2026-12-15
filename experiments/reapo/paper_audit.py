"""Offline recheck for completed evaluations, frozen choices and training handoffs."""

from collections import Counter
from math import isclose

from study import BENCH, MODEL, RELEASES
from suite import atomic_text, encoded, read


def check_panel(folder, names, repeats, version, bench):
    audit = read(folder / "audited.json")
    if (audit["n"], audit["repeats"], audit["version"]) != (
        len(names),
        repeats,
        version,
    ):
        raise ValueError(f"Bad request binding {folder}")
    expected = {(n, i) for n in names for i in range(1, repeats + 1)}
    results = {}
    errors = Counter()
    usage = Counter()
    for p in folder.glob("**/run_*/results/*.json"):
        r = read(p)
        k = r["datapoint_name"], int(p.parents[1].name[4:])
        if k not in expected or k in results or r["score"] not in (0, 1):
            raise ValueError(f"Bad test record {p}")
        results[k] = int(r["score"])
        answer = r.get("agent_output") or {}
        if isinstance(answer, dict) and answer.get("type") == "error":
            errors[answer.get("title", "unknown")] += 1
        cost = p.parents[1] / "cost.json"
        if cost.exists():
            raw = read(cost)
            for key in (
                "input_tokens",
                "output_tokens",
                "cached_tokens",
                "num_llm_calls",
                "total_cost_usd",
            ):
                usage[key] += raw.get(key) or 0
    if set(results) != expected:
        raise ValueError(f"Incomplete coverage in {folder}")
    counts = [sum(results[n, i] for n in names) for i in range(1, repeats + 1)]
    off = read(folder / "final_score_per_agent.json")
    if len(off) != 1 or MODEL not in next(iter(off)):
        raise ValueError("Unexpected official model")
    row = next(iter(off.values()))[bench + "__" + version]["all_data"]
    if counts != audit["correct"] or not isclose(
        row["runs_mean"], sum(counts) / len(results), abs_tol=0.0001
    ):
        raise ValueError(f"Mean mismatch {folder}")
    if any(
        not isclose(row["runs"]["run_" + str(i)], v / len(names), abs_tol=0.0001)
        for i, v in enumerate(counts, 1)
    ):
        raise ValueError(f"Per-repeat mismatch {folder}")
    return (
        dict(
            positions=len(results),
            correct=counts,
            recorded_errors=dict(errors),
            gym_usage_estimate=dict(usage),
        ),
        results,
    )


def recheck(root):
    schedule = read(root / "schedule.json")
    cells = []
    pending = []
    verified = 0
    for b, methods in schedule.items():
        spec = read(root / "protocol" / (b + ".json"))
        ids = {k: [r["name"] for r in v] for k, v in spec["splits"].items()}
        if tuple(len(ids[k]) for k in ("train", "val", "test")) != BENCH[b]:
            raise ValueError("Unexpected split")
        for m in methods:
            cell = root / "cells" / b / m
            state = cell / "state.json"
            done = state.exists() and read(state)["status"] == "verified"
            if not done:
                pending.append([b, m])
            panels = {}
            sensitivity = []
            best = None
            for p in sorted(cell.glob("requests/*.json")):
                req = read(p)
                folder = cell / "evals" / p.stem
                if not (folder / "audited.json").exists():
                    continue
                split = (
                    "train"
                    if p.stem.startswith("train-")
                    else "val" if p.stem.startswith("val-") else "test"
                )
                repeats = 5 if split == "test" else 1
                if (
                    req["model"] != MODEL
                    or req["names"] != ids[split]
                    or req["repeats"] != repeats
                ):
                    raise ValueError(f"Split or solver changed {p}")
                if split == "test":
                    expected = (
                        m
                        if m in RELEASES
                        else "cf-" + read(cell / "frozen.json")["id"] + "-test"
                    )
                    if req["version"] != expected:
                        raise ValueError(f"Wrong frozen version {p}")
                report, scored = check_panel(
                    folder, ids[split], repeats, req["version"], b
                )
                panels[p.stem] = report
                if split == "val" and b == "hover":
                    ident = p.stem.removeprefix("val-")
                    sensitivity.append(
                        dict(
                            id=ident,
                            correct_299=report["correct"][0] - scored["val-057", 1],
                        )
                    )
            if done:
                test = "published-" + m if m in RELEASES else "test-frozen"
                if test not in panels:
                    raise ValueError(f"Verified row missing test {cell}")
                verified += 1
                if m not in RELEASES:
                    frozen = read(cell / "frozen.json")
                    trials = read(cell / "trials.json")
                    if m == "reapo-terra":
                        win = max(trials, key=lambda t: t["correct"])
                    else:
                        pool = [trials[0]]
                        for r in sorted(trials[1:], key=lambda x: -x["correct"]):
                            if all(t["candidate"] != r["candidate"] for t in pool):
                                pool.append(r)
                            if len(pool) == 3:
                                break
                        win = max(
                            pool,
                            key=lambda t: (
                                panels["val-" + t["id"]]["correct"][0],
                                -t["round"],
                            ),
                        )
                        if sensitivity:
                            idx = {x["id"]: x["correct_299"] for x in sensitivity}
                            best = max(pool, key=lambda t: (idx[t["id"]], -t["round"]))[
                                "id"
                            ]
                    if (win["id"], win["candidate"]) != (
                        frozen["id"],
                        frozen["candidate"],
                    ):
                        raise ValueError(f"Selection mismatch {cell}")
                    if m == "codefree-terra":
                        if len(trials) != 6:
                            raise ValueError("Expected baseline and five proposals")
                        parent = trials[0]
                        for t in trials[1:]:
                            rd = cell / "rounds" / t["id"]
                            decision = read(rd / "decision.json")
                            if any(
                                not (rd / k / "result.json").exists()
                                for k in ["monitor", "attribute", "revise"]
                            ):
                                raise ValueError("Missing handoff")
                            if (
                                decision["parent"] != parent["id"]
                                or t["correct"]
                                != panels["train-" + t["id"]]["correct"][0]
                            ):
                                raise ValueError("Invalid trajectory")
                            if {
                                **parent["candidate"],
                                **read(rd / "revise/result.json")["edits"],
                            } != t["candidate"]:
                                raise ValueError("Wrong edits")
                            if decision["accepted"] != (
                                t["correct"] > parent["correct"]
                            ):
                                raise ValueError("Bad promotion")
                            if decision["accepted"]:
                                parent = t
            cells.append(
                dict(
                    benchmark=b,
                    method=m,
                    verified=done,
                    panels=panels,
                    without_val_057=sensitivity,
                    selected_without_val_057=best,
                )
            )
    result = dict(verified=verified, pending=pending, cells=cells)
    atomic_text(root / "results" / "audit.json", encoded(result))
    return result
