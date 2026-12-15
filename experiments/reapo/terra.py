"""Five whole-training proposals, validation selection and a single frozen evaluation."""

import argparse
import fcntl
import sys
from pathlib import Path
import yaml

from gym_adapter import Gym, bind, load, save
from study import BENCH, MODEL, RELEASE
from terra_roles import OPT, ROLES, skills, panel, invoke
from transport import ProviderOutage

OURS = "codefree-terra"
NATIVE = "reapo-terra"
MATCH = "reapo-terra-val"
ORDER = {
    "hover": ["summarize1", "create_query_hop2", "summarize2", "create_query_hop3"],
    "hotpotqa": ["summarize1", "create_query_hop2", "summarize2", "final_answer"],
    "aime_2025_agent": ["solve"],
}
TASK = {
    "hover": "Retrieve every required Wikipedia title. The first BM25 search uses the claim directly. Later BM25 searches use the generated queries. Union of 7, 7 and 10 passages is scored. One missing title fails.",
    "hotpotqa": "Two BM25 searches each retrieve 7 passages, first for the question then for query 2. The final predictor sees only the question and two summaries. Normalized answer exact match.",
    "aime_2025_agent": "Solve the contest problem. Provide reasoning and an integer answer from 0 to 999 in the DSPy fields. The final integer alone is scored.",
}


def total(rec):
    return sum(s for s, _ in rec.values())


def strategy(step, history):
    if step == 1:
        return "cover all active modules"
    if len(history) >= 2 and all(not r["accepted"] for r in history[-2:]):
        return "plateau: try an alternative mechanism, preferably another module"
    if not history[-1]["accepted"]:
        return (
            "repair the regression or test another hypothesis from the retained parent"
        )
    return "refine the weakest remaining stage"


def shortlist(trials):
    result = [trials[0]]
    for r in sorted(trials[1:], key=lambda t: -t["correct"]):
        if all(r["candidate"] != x["candidate"] for x in result):
            result.append(r)
        if len(result) == 3:
            break
    return result


def choose(values):
    return max(values, key=lambda r: (r["val_correct"], -r["round"]))


def evaluate(g, id_, cfg, split):
    return g.evaluate(split + "-" + id_, g.register(id_, cfg, split), g.rows(split))


def train(g):
    o = g.out
    b = g.bench
    sk = skills()
    train_rows = g.rows("train")
    bind(
        o / "plan.json",
        dict(
            protocol="terra-1",
            rounds=5,
            seed=41,
            skills=sk,
            training_ids=list(train_rows),
            optimizer=OPT,
            solver=MODEL,
            release=RELEASE,
            task=TASK[b],
            execution_order=ORDER[b],
        ),
    )
    base = g.baseline()
    if set(base) != set(ORDER[b]):
        raise ValueError("Unbound module")
    bind(o / "candidates/base.json", base)
    records = evaluate(g, "base", base, "train")
    trials = [dict(round=0, id="base", correct=total(records), candidate=base)]
    bind(o / "rounds/r0/score.json", trials[0])
    current = trials[0]
    previous = None
    history = []
    for i in range(1, 6):
        ident = f"r{i}"
        rd = o / "rounds" / ident
        packet = {
            "round": i,
            "task": TASK[b],
            "execution_order": ORDER[b],
            "parent": current["candidate"],
            "train_correct": current["correct"],
            "n": len(train_rows),
            "strategy": strategy(i, history),
            "history": history,
            "panel": panel(train_rows, records, i, previous),
        }
        bind(rd / "panel.json", packet)
        for kind, key in zip(ROLES, ("monitor", "diagnosis", "revision")):
            result = invoke(kind, rd / kind, sk[kind], packet)
            packet = {**packet, key: result}
        proposal = {**current["candidate"], **packet["revision"]["edits"]}
        bind(o / "candidates" / (ident + ".json"), proposal)
        new = evaluate(g, ident, proposal, "train")
        row = dict(round=i, id=ident, correct=total(new), candidate=proposal)
        trials.append(row)
        accepted = row["correct"] > current["correct"]
        flip = lambda v: [
            k for k in train_rows if new[k, 1][0] == v and records[k, 1][0] != v
        ]
        repaired, broken = flip(1), flip(0)
        decision = dict(
            round=i,
            parent=current["id"],
            parent_correct=current["correct"],
            correct=row["correct"],
            accepted=accepted,
            fixed=repaired,
            regressed=broken,
            cited_fixed=sorted(set(repaired) & set(packet["diagnosis"]["cases"])),
            controls_lost=sorted(set(broken) & set(packet["monitor"]["controls"])),
            edits=packet["revision"]["edits"],
            prediction=packet["diagnosis"]["prediction"],
            reason=packet["revision"]["reason"],
            risk=packet["revision"]["risk"],
        )
        bind(rd / "decision.json", decision)
        bind(rd / "score.json", row)
        history.append(
            {k: v for k, v in decision.items() if k not in ("fixed", "regressed")}
        )
        if accepted:
            previous, records, current = records, new, row
        else:
            previous = new
    return trials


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
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        g = Gym(a.gym, a.out, a.bench, a.workers)
        if a.method == OURS:
            rows = train(g)
        else:
            rows = author_trials(g, a.search)
        finish(g, rows, a.method)


if __name__ == "__main__":
    try:
        main()
    except ProviderOutage as exc:
        print(exc, file=sys.stderr)
        sys.exit(75)
