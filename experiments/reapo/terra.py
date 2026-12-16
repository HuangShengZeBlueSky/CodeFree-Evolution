"""Five whole-training proposals, validation selection and a single frozen evaluation."""

import argparse
import fcntl
import sys
from pathlib import Path
import yaml

from gym_adapter import Gym, bind, load
from study import (
    BENCH,
    MODEL,
    RELEASE,
    HERE,
    OURS_TERRA as OURS,
    REAPO_TERRA as NATIVE,
    REAPO_TERRA_VAL as MATCH,
    OPT,
)
from loop import choose, evolve, shortlist, strategy
from terra_roles import skills, panel, invoke
from transport import ProviderOutage

TASKS = load(HERE / "skills/terra/tasks.json")


def total(rec):
    return sum(s for s, _ in rec.values())


def evaluate(g, id_, cfg, split):
    return g.evaluate(split + "-" + id_, g.register(id_, cfg, split), g.rows(split))


def train(g, protocol="terra-1", *, rounds=5):
    """Bind the host adapters once. The loop only gets a training capability."""
    out = g.out
    task = TASKS[g.bench]
    prompts = skills(protocol)
    rows = g.rows("train")
    base = g.baseline()
    if set(base) != set(task["execution_order"]):
        raise ValueError("Unbound module")
    bind(
        out / "plan.json",
        dict(
            protocol=protocol,
            rounds=rounds,
            seed=41,
            skills=prompts,
            training_ids=list(rows),
            optimizer=OPT,
            solver=MODEL,
            release=RELEASE,
            **task,
        ),
    )

    def measure(name, candidate):
        bind(out / "candidates" / (name + ".json"), candidate)
        return evaluate(g, name, candidate, "train")

    def ask(step, role, context):
        return invoke(role, out / "rounds" / f"r{step}" / role, prompts[role], context)

    def observe(step, name, data):
        bind(out / "rounds" / f"r{step}" / (name + ".json"), data)

    def sample(records, step, prior):
        if protocol == "terra-1":
            return panel(rows, records, step, prior)
        return panel(rows, records, step, prior, paired=True)

    return evolve(
        task,
        base,
        list(rows),
        measure,
        sample,
        ask,
        observe,
        protocol=protocol,
        rounds=rounds,
    )


def author_trials(g, search):
    conf = yaml.safe_load((g.agent / "agent.yaml").read_text())["agent"]
    slots = conf.get("signature_prompts") or {"solve": conf["system_prompt"]}
    selected = load(search / "best_round.json")
    rows = []
    for f in sorted(search.glob("round_*/round_stats.json")):
        stat = load(f)
        snap = f.parent / "evaluated_prompts"
        if stat["datapoints"] != BENCH[g.bench][0] or stat["model"] != MODEL:
            raise ValueError("ReAPO coverage")
        cfg = {
            k: (snap / v.removeprefix("core::")).read_text() for k, v in slots.items()
        }
        i = int(f.parent.name.split("_")[-1])
        rows.append(
            dict(
                round=i,
                id=f"r{i}",
                correct=round(stat["score"] * stat["datapoints"]),
                candidate=cfg,
            )
        )
    if not rows or rows[0]["round"] != 0 or len(rows) > 6:
        raise ValueError("Unexpected ReAPO rounds")
    if max(rows, key=lambda x: x["correct"])["round"] != int(
        selected["round"].split("_")[-1]
    ):
        raise ValueError("Best round disagrees with scores")
    return rows


def finish(g, rows, method):
    out = g.out
    bind(out / "trials.json", rows)
    if method == NATIVE:
        win = max(rows, key=lambda x: x["correct"])
        policy = "upstream training maximum"
    else:
        options = []
        for t in shortlist(rows):
            rec = evaluate(g, t["id"], t["candidate"], "val")
            options.append(dict(t, val_correct=total(rec), val_n=len(rec)))
            bind(out / "validation" / (t["id"] + ".json"), options[-1])
        win = choose(options)
        policy = "baseline and best two distinct proposals by train; highest validation, earlier tie"
    frozen = dict(win, policy=policy, optimizer=OPT, solver=MODEL, benchmark=g.bench)
    bind(out / "frozen.json", frozen)
    g.evaluate(
        "test-frozen",
        g.register(win["id"], win["candidate"], "test"),
        g.rows("test"),
        5,
    )
    bind(out / "test.json", load(out / "evals/test-frozen/audited.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gym", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("bench", choices=BENCH)
    p.add_argument("method", choices=[OURS, NATIVE, MATCH])
    p.add_argument("workers", type=int)
    p.add_argument("--search", type=Path)
    p.add_argument("--protocol", choices=("terra-1", "paired"), default="terra-1")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        g = Gym(a.gym, a.out, a.bench, a.workers)
        if a.method == OURS:
            rows = train(g, a.protocol)
        else:
            rows = author_trials(g, a.search)
        finish(g, rows, a.method)


if __name__ == "__main__":
    try:
        main()
    except ProviderOutage as exc:
        print(exc, file=sys.stderr)
        sys.exit(75)
