"""Paired from-scratch searches. Only the number of valid ReAPO rounds crosses to CodeFree."""

import argparse, fcntl, sys, os, time, subprocess, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from gym_adapter import Gym, bind, save, load
from paper import preflight, audit_search
from study import MODEL, OPT, BENCH, HERE
from terra import train, author_trials, finish, NATIVE
from transport import ProviderOutage


def matched_rounds(search, n):
    rounds = sorted(search.glob("round_*/round_stats.json"))
    if not 1 <= len(rounds) <= 6:
        raise ValueError("invalid search length")
    for i, f in enumerate(rounds):
        record = load(f)
        if (
            f.parent.name != f"round_{i:03}"
            or record["datapoints"] != n
            or len(record["runs"]) != 1
        ):
            raise ValueError("partial or duplicate rounds require separate accounting")
    experiments = {
        x.name
        for x in (search.parent / "experiments").glob("*/")
        if x.name != "run_logs" and any(x.glob("**/run_*/results/*.json"))
    }
    if experiments != {load(f)["experiment_name"] for f in rounds}:
        raise ValueError("extra rollouts")
    return len(rounds) - 1


def pair(root, gym, b, i, workers):
    out = root / b / f"rep{i}"
    out.mkdir(parents=True, exist_ok=True)

    def stage(name, **kw):
        print(time.strftime("%F %T"), b, i, name, kw, flush=True)
        save(out / "status.json", dict(stage=name, **kw))

    data = preflight(gym, b, root)
    loc = out / "search"
    loc.mkdir(exist_ok=True)
    stage("ReAPO")
    with (out / "search.log").open("a") as log:
        rc = subprocess.call(
            [sys.executable, HERE / "fresh_search.py", gym, loc, b, OPT, str(workers)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if rc == 75:
        raise ProviderOutage("temporary search outage")
    if rc:
        raise RuntimeError("see search.log")
    paths = list((loc / "gym").glob("tmp_react_optimizer_*/best_round.json"))
    if len(paths) != 1:
        raise ValueError("missing selection")
    s = paths[0].parent
    audit_search(s, b, data)
    k = matched_rounds(s, BENCH[b][0])
    bind(out / "budget.json", dict(proposals=k, positions_each=(k + 1) * BENCH[b][0]))
    agents = {}
    for method in ["ours", "reapo"]:
        dest = out / method
        dest.mkdir(exist_ok=True)
        agents[method] = Gym(gym, dest, b, workers)
    stage("CodeFree", rounds=k)
    trials = {
        "ours": train(agents["ours"], rounds=k),
        "reapo": author_trials(agents["reapo"], s),
    }
    if {k: v.strip() for k, v in trials["reapo"][0]["candidate"].items()} != trials[
        "ours"
    ][0]["candidate"]:
        raise ValueError("unequal initial instructions")
    bind(
        out / "selections.json",
        {m: max(ts, key=lambda x: x["correct"]) for m, ts in trials.items()},
    )
    results = {}
    for m in (["ours", "reapo"] if i % 2 else ["reapo", "ours"]):
        stage("testing " + m, rounds=k)
        finish(agents[m], trials[m], NATIVE)
        a = load(out / m / "test.json")
        results[m] = dict(
            per_repeat=a["correct"],
            total=a["n"] * a["repeats"],
            correct=sum(a["correct"]),
        )
    bind(out / "results.json", results)
    stage("verified", rounds=k, results=results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gym", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(AGENTS_GYM_LLM_BACKEND="langchain", PYTHONUNBUFFERED="1")
    lock = (root / "study.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    bind(
        root / "design.json",
        dict(
            replicates=3,
            benchmarks={k:list(v) for k,v in BENCH.items()},
            optimizer=OPT,
            solver=MODEL,
            ours="terra-1",
            selection="earliest training maximum",
            budget="same number of full training evaluations as native ReAPO including baseline, ceiling six",
            validation=0,
            test_repeats=5,
        ),
    )

    def run(b):
        for i in range(1, 4):
            out = root / b / f"rep{i}"
            if (out / "results.json").exists():
                continue
            for attempt in range(6):
                try:
                    pair(root, a.gym.resolve(), b, i, a.workers)
                    break
                except ProviderOutage:
                    if attempt < 5:
                        time.sleep(min(20 * 2**attempt, 240))
                        continue
                    save(out / "status.json", dict(stage="failed", error="outage"))
                except Exception as exc:
                    save(
                        out / "status.json",
                        dict(
                            stage="failed",
                            error=type(exc).__name__,
                            detail=str(exc)[:400],
                        ),
                    )
                    print(b, i, type(exc).__name__, str(exc)[:240], flush=True)
                    break

    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(run, BENCH))
    if len(list(root.glob("*/rep*/results.json"))) != 9:
        sys.exit("Incomplete pairs: inspect status files")


if __name__ == "__main__":
    main()
