"""Single entry for the Terra study. Bootstrap with stdlib, then run in the official environment."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from study import (
    HERE,
    MODEL,
    BENCH,
    RELEASE,
    methods,
    OURS_TERRA as OURS,
    REAPO_TERRA as NATIVE,
    REAPO_TERRA_VAL as MATCH,
    OPT,
)
from suite import prepare, atomic_text, encoded, read


def plan(benches, only):
    return {
        b: ([OURS] if only in ("all", "ours") else [])
        + ([NATIVE, MATCH] if only in ("all", "reapo") else [])
        + (methods(b)[::-1] if only in ("all", "baselines") else [])
        for b in benches
    }


def preflight(gym, b, root):
    import yaml
    from gym_adapter import bind

    src = gym / "src/agents_gym_core/agents" / b
    reg = yaml.safe_load((src / "versions.yaml").read_text())
    if not (src / ".gym_init_done").exists():
        raise ValueError("Run gym init for " + b)
    splits = {}
    seen = {}
    overlap = []
    for split, n in zip(("train", "val", "test"), BENCH[b]):
        path = src / reg[split]["agent"]["evaluation_sets"][0].removeprefix("core::")
        rows = read(path)["evaluations"]
        if len(rows) != n or len({r["name"] for r in rows}) != n:
            raise ValueError("Split mismatch " + b)
        keys = {json.dumps(r["inputs"], sort_keys=True) for r in rows}
        if len(keys) != n:
            raise ValueError("Duplicate inputs within split " + b)
        current = {json.dumps(r["inputs"], sort_keys=True): r["name"] for r in rows}
        for key in sorted(seen.keys() & keys):
            overlap.append([seen[key], current[key]])
        known = [["train-107", "val-057"]] if b == "hover" and split != "train" else []
        if overlap != known:
            raise ValueError("Unexpected cross-split duplication " + b)
        seen.update(current)
        splits[split] = [
            {k: r[k] for k in ("name", "inputs", "evaluationCriterias")} for r in rows
        ]
    sets = {}
    for name in methods(b):
        a = reg[name]["agent"]
        if a["evaluation_sets"] != reg["test"]["agent"]["evaluation_sets"]:
            raise ValueError("Wrong test set")
        refs = a.get("signature_prompts") or {"solve": a["system_prompt"]}
        refs = {
            **refs,
            **{"demo-" + k: v for k, v in a.get("signature_demos", {}).items()},
        }
        sets[name] = {
            k: (src / p.removeprefix("core::")).read_text() for k, p in refs.items()
        }
    bind(
        root / "protocol" / (b + ".json"),
        dict(
            overlap=overlap,
            splits=splits,
            variants=sets,
            solver=MODEL,
            optimizer=OPT,
            release=RELEASE,
        ),
    )
    return splits


def audit_search(search, b, splits):
    from agents_gym_core.runtime.run_utils import is_endpoint_error

    sessions = [read(f) for f in (search / "sessions").glob("*.json")]
    if not sessions or any(
        s["optimizer_model"] != OPT or s["model"] != MODEL for s in sessions
    ):
        raise ValueError("ReAPO optimizer mismatch")
    expected = {r["name"] for r in splits["train"]}
    for f in search.glob("round_*/round_stats.json"):
        st = read(f)
        folder = search.parent / "experiments" / st["experiment_name"]
        records = [read(p) for p in folder.glob("**/run_*/results/*.json")]
        if (
            len(records) != len(expected)
            or {r["datapoint_name"] for r in records} != expected
            or any(is_endpoint_error(r.get("agent_output")) for r in records)
        ):
            raise ValueError("Incomplete or contaminated ReAPO feedback: " + str(f))
        if abs(sum(r["score"] for r in records) / len(records) - st["score"]) > 0.0001:
            raise ValueError("ReAPO score mismatch")


def execute(args, root, gym, py, env, tasks):
    from gym_adapter import Gym, bind
    from paper_board import publish
    from terra_roles import skills
    from transport import ProviderOutage

    root.mkdir(exist_ok=True, parents=True)
    lock = (root / "paper.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    expected = read(root / "schedule.json") if (root / "schedule.json").exists() else {}
    for b, names in tasks.items():
        expected[b] = list(dict.fromkeys(expected.get(b, []) + names))
    if any(OURS in names for names in tasks.values()):
        bind(root / "protocol/skills.json", skills(args.protocol))
        bind(root / "protocol/loop.json", {"protocol": args.protocol, "rounds": 5})
    atomic_text(root / "schedule.json", encoded(expected))
    splits = {b: preflight(gym, b, root) for b in tasks}
    done = threading.Event()

    def report():
        while not done.is_set():
            try:
                publish(root)
            except Exception as e:
                print("Report:", str(e), flush=True)
            done.wait(25)

    publisher = threading.Thread(target=report, daemon=True)
    publisher.start()
    errors = []

    def work(item):
        b, m = item
        cell = root / "cells" / b / m
        cell.mkdir(exist_ok=True, parents=True)

        def state(status, **info):
            atomic_text(
                cell / "state.json",
                encoded(dict(status=status, updated=time.time(), **info)),
            )
            print(time.strftime("%F %T"), b, m, status, flush=True)

        def run(cmd):
            for attempt in range(8):
                with (cell / "driver.log").open("a") as f:
                    code = subprocess.call(
                        cmd, env=env, stdout=f, stderr=subprocess.STDOUT
                    )
                if code == 0:
                    return
                if code != 75:
                    raise RuntimeError(f"exit {code}. Inspect {cell}/driver.log")
                state("backoff", attempt=attempt + 1)
                time.sleep(min(20 * 2**attempt, 240))
            raise ProviderOutage("Repeated provider outage")

        try:
            # A verified cell is immutable. Recheck raw results at the end without
            # resending a paid request if an archive has been damaged.
            if (cell / "state.json").exists() and read(cell / "state.json")[
                "status"
            ] == "verified":
                return
            state("running")
            if m in methods(b):
                run(
                    [
                        py,
                        HERE / "run.py",
                        "reproduce",
                        "--gym",
                        gym,
                        "--bench",
                        b,
                        "--output",
                        cell,
                        "--workers",
                        str(args.workers),
                        "--versions",
                        m,
                    ]
                )
                label = "published-" + m
                v = m
            else:
                cmd = [py, HERE / "terra.py", gym, cell, b, m, str(args.workers)]
                if m == OURS:
                    cmd += ["--protocol", args.protocol]
                if m != OURS:
                    loc = root / "search" / b
                    loc.mkdir(exist_ok=True, parents=True)
                    run(
                        [
                            py,
                            HERE / "fresh_search.py",
                            gym,
                            loc,
                            b,
                            OPT,
                            str(args.workers),
                        ]
                    )
                    paths = list(
                        (loc / "gym").glob("tmp_react_optimizer_*/best_round.json")
                    )
                    if len(paths) != 1:
                        raise ValueError("No unique best round")
                    audit_search(paths[0].parent, b, splits[b])
                    cmd += ["--search", paths[0].parent]
                run(cmd)
                frozen = read(cell / "frozen.json")
                label = "test-frozen"
                v = "cf-" + frozen["id"] + "-test"
            g = Gym(gym, cell, b, args.workers)
            if m not in methods(b):
                if g.register(frozen["id"], frozen["candidate"], "test") != v:
                    raise ValueError("Bad binding")
            g.audit(
                cell / "evals" / label, v, [r["name"] for r in splits[b]["test"]], 5
            )
            state("verified")
        except Exception as exc:
            errors.append((b, m, str(exc)))
            state("failed", reason=str(exc)[:500])

    # One sequential queue per task keeps the two ReAPO selectors on one search.
    def run_bench(b):
        for m in tasks[b]:
            if (
                m == MATCH
                and (root / "cells" / b / NATIVE / "state.json").is_file()
                and read(root / "cells" / b / NATIVE / "state.json")["status"]
                == "failed"
            ):
                errors.append((b, m, "upstream search or evaluation failed"))
                continue
            work((b, m))

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run_bench, tasks))
    done.set()
    publisher.join()
    from paper_audit import recheck

    recheck(root)
    publish(root)
    if errors:
        raise RuntimeError(str(errors))
    print(
        "Verified", sum(map(len, tasks.values())), "cells", root / "results/index.html"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--reference",
        type=Path,
        help="Earlier audited study to display beside this run, excluded from all model packets",
    )
    p.add_argument(
        "--protocol",
        choices=["terra-1", "paired"],
        default="terra-1",
        help="Choose the CodeFree context and skill pack",
    )
    p.add_argument(
        "--gym", type=Path, default=Path.home() / ".cache/codefree-evolution" / RELEASE
    )
    p.add_argument("--python", type=Path)
    p.add_argument("--bench", action="append", choices=BENCH)
    p.add_argument(
        "--only", choices=["all", "ours", "reapo", "baselines"], default="all"
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument(
        "--audit",
        action="store_true",
        help="Recompute audited panels offline, including HoVer validation sensitivity",
    )
    p.add_argument("--prepared", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    root = (
        (
            a.output
            or Path.home()
            / ("codefree-terra" if a.protocol == "terra-1" else "codefree-paired")
        )
        .expanduser()
        .resolve()
    )
    gym = a.gym.expanduser().resolve()
    tasks = plan(a.bench or BENCH, a.only)
    if a.workers < 1 or a.jobs < 1:
        p.error("positive jobs and workers required")
    if a.plan:
        print(
            encoded(
                dict(
                    cells=tasks,
                    protocol=a.protocol,
                    total=sum(map(len, tasks.values())),
                    optimizer=OPT,
                    solver=MODEL,
                    release=RELEASE,
                    rounds=5,
                    repeats=5,
                    output=str(root),
                )
            )
        )
        return
    if a.audit:
        from paper_audit import recheck

        result = recheck(root)
        print(
            "Verified",
            result["verified"],
            "pending",
            len(result["pending"]),
            root / "results/audit.json",
        )
        return
    if a.reference:
        from paper_board import attach_reference

        if a.protocol != "paired" or a.only != "ours":
            p.error("--reference is for --protocol paired --only ours")
        reference = a.reference.expanduser().resolve()
        if root == reference:
            p.error("Keep reference and new results separate")
        attach_reference(root, reference)
    if a.report:
        from paper_board import publish

        publish(root)
        return
    if gym == root or gym in root.parents:
        raise ValueError("Place results outside the gym")
    py = (
        Path(os.path.abspath(a.python.expanduser()))
        if a.python
        else gym / ".venv/bin/python"
    )
    env = dict(os.environ, AGENTS_GYM_LLM_BACKEND="langchain", PYTHONUNBUFFERED="1")
    if not env.get("OPENAI_API_KEY"):
        p.error("Set OPENAI_API_KEY")
    if not a.prepared:
        prepare(gym, py, tasks, env, a.python is not None)
        os.execve(
            str(py), [str(py), str(HERE / "paper.py"), *sys.argv[1:], "--prepared"], env
        )
    execute(a, root, gym, py, env, tasks)


if __name__ == "__main__":
    main()
