"""Cold-start archive search. The optimizer sees only training records."""

from pathlib import Path
import argparse, fcntl, json, os, sys, time, random, re, string
from collections import Counter
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
from study import HERE, BENCH, MODEL, OPT
from gym_adapter import Gym, bind, load, save
from paper import preflight
from loop import role_input
from terra_roles import card, invoke
from transport import ProviderOutage


def normalize(x):
    return " ".join(
        re.sub(
            r"\b(a|an|the)\b",
            " ",
            str(x).lower().translate(str.maketrans("", "", string.punctuation)),
        ).split()
    )


def category(b, c):
    if c["score"]:
        return "pass"
    a = c["actual"] or {}
    if a.get("type") == "error":
        return "execution_or_parse"
    if b == "hover":
        gold = {normalize(t) for t in c["expected"]["gold_titles"]}
        found = {normalize(t) for titles in a.values() for t in titles}
        return f"missing_{len(gold-found)}_titles"
    if b == "hotpotqa":
        gold = " " + normalize(c["expected"]["answer"]) + " "
        if gold in " " + normalize(a.get("answer", "")) + " ":
            return "answer_contains_gold"
        text = " ".join(
            x.split("[[ ## summary ## ]]")[-1]
            for x in c["stage_outputs_in_order"][0:3:2]
        )
        return (
            "span_in_summary"
            if gold in " " + normalize(text) + " "
            else "span_unobserved_in_summary_excerpt"
        )
    return "incorrect_integer"


def rank(a):
    return sorted(a, key=lambda x: -sum(a[x]["hits"].values()) / a[x]["runs"])


def donor(a, p):
    def merit(k):
        return sum(
            max(0, v / a[k]["runs"] - a[p]["hits"][q] / a[p]["runs"])
            for q, v in a[k]["hits"].items()
        )

    return max((k for k in rank(a) if k != p), key=merit, default=None)


def crossover(a, p, d, keys):
    if d is None:
        return None
    for size in range(1, len(keys)):
        for sub in combinations(keys, size):
            cfg = {**a[p]["cfg"], **{k: a[d]["cfg"][k] for k in sub}}
            if all(cfg != v["cfg"] for v in a.values()):
                return cfg
    return None


def sample(rows, a, p, d, step, b):
    rng = random.Random(1600 + step)

    def cards(k):
        return {q: card(rows[q], rec) for q, rec in a[k]["last"].items()}

    current = cards(p)
    other = cards(d) if d else {}
    buckets = Counter(category(b, x) for x in current.values())
    selected = {}
    for score, cap in [(0, 12), (1, 6)]:
        group = [q for q in sorted(rows) if current[q]["score"] == score]
        rng.shuffle(group)
        flip = [q for q in group if d and other[q]["score"] != score]
        stable = [q for q in group if q not in flip]
        take = max(cap // 2, cap - len(stable))
        for q in (flip[:take] + stable + flip[take:])[:cap]:
            x = current[q]
            x["observed_class"] = category(b, x)
            if d:
                x["comparison"] = dict(
                    version=d,
                    **{
                        k: other[q][k]
                        for k in ["actual", "score", "stage_outputs_in_order"]
                    },
                )
            selected[q] = x
    return selected, dict(buckets)


def optimize(root, g, b):
    o = g.out
    rows = g.rows("train")
    task = load(HERE / "skills/terra/tasks.json")[b]
    prompt = {
        k: (HERE / "skills/archive" / k / "SKILL.md").read_text()
        for k in ("monitor", "attribute", "revise")
    }
    guide = load(HERE / "skills/archive/guides.json")[b]
    extra = 6 if b == "aime_2025_agent" else 3
    bind(
        o / "plan.json",
        dict(
            task=task,
            prompts=prompt,
            guide=guide,
            solver=MODEL,
            optimizer=OPT,
            rounds=5,
            confirm_repeats=extra,
            train=list(rows),
            sampling_seed=1600,
        ),
    )

    def status(label, **kw):
        save(o / "status.json", dict(label=label, at=time.time(), **kw))
        print(time.strftime("%T"), b, label, kw, flush=True)

    def evaluate(label, ident, config, split, names, reps=1):
        if not (o / "evals" / label / "audited.json").exists():
            status(label, n=len(names) * reps)
        return g.evaluate(label, g.register(ident, config, split), names, reps)

    a = {}
    history = []

    def add(label, ident, cfg):
        bind(o / "candidates" / (ident + ".json"), cfg)
        rec = evaluate(label, ident, cfg, "train", rows)
        entry = a.setdefault(ident, dict(cfg=cfg, hits=Counter(), runs=0))
        entry["runs"] += 1
        entry["last"] = {q: rec[q, 1] for q in rows}
        entry["hits"].update({q: v[0] for q, v in entry["last"].items()})
        return sum(x[0] for x in rec.values())

    add("train-base", "base", g.baseline())
    for step in range(1, 6):
        rd = o / "rounds" / f"r{step}"
        p = rank(a)[0]
        d = donor(a, p)
        evidence, counts = sample(rows, a, p, d, step, b)
        packet = dict(
            **task,
            task_guide=guide,
            round=step,
            protocol="race",
            parent=a[p]["cfg"],
            parent_version=p,
            donor=a[d]["cfg"] if d else None,
            donor_version=d,
            panel=evidence,
            history=history[-2:],
            latest_parent_counts=counts,
        )

        def call(k, ctx):
            if not (rd / k / "result.json").exists():
                status(f"r{step}-{k}")
            return invoke(k, rd / k, prompt[k], ctx)

        monitor = call("monitor", role_input("monitor", packet, "paired"))
        focus = role_input("attribute", dict(packet, monitor=monitor), "paired")
        dx = call("attribute", focus)
        variants = call("revise", dict(focus, diagnosis=dx))["proposals"]
        scores = []
        for j, edit in enumerate(variants, 1):
            cfg = {**a[p]["cfg"], **edit["edits"]}
            ident = next((k for k, v in a.items() if v["cfg"] == cfg), f"r{step}c{j}")
            count = add(f"train-r{step}c{j}", ident, cfg)
            scores.append(
                dict(
                    id=ident,
                    correct=count,
                    modules=list(edit["edits"]),
                    why=edit["reason"],
                )
            )
        if step > 1:
            keys = list(dict.fromkeys(dx["scope"] + task["execution_order"]))
            cfg = crossover(a, p, d, keys)
            ident = f"r{step}x" if cfg else rank(a)[0]
            count = add(f"train-r{step}x", ident, cfg or a[ident]["cfg"])
            scores.append(
                dict(id=ident, correct=count, operation="swap" if cfg else "replicate")
            )
        summary = dict(step=step, parent=p, donor=d, outcomes=scores, leader=rank(a)[0])
        bind(rd / "decision.json", summary)
        history.append(summary)
    # Selection starts after the last role has returned. No feedback to the archive.
    val = g.rows("val")
    pool = ["base"] + [x for x in rank(a) if x != "base"][:5]

    def total(rec):
        return sum(x[0] for x in rec.values())

    first = {k: total(evaluate("val-" + k, k, a[k]["cfg"], "val", val)) for k in pool}
    finalists = sorted(pool, key=lambda k: -first[k])[:2]
    combined = {
        k: first[k] + total(evaluate("confirm-" + k, k, a[k]["cfg"], "val", val, extra))
        for k in finalists
    }
    best = max(finalists, key=combined.get)
    bind(
        o / "frozen.json",
        dict(
            benchmark=b,
            id=best,
            candidate=a[best]["cfg"],
            optimizer=OPT,
            solver=MODEL,
            first=first,
            confirmation=combined,
            val_correct=combined[best],
            val_n=len(val) * (1 + extra),
        ),
    )
    test = evaluate("test-frozen", best, a[best]["cfg"], "test", g.rows("test"), 5)
    result = load(o / "evals/test-frozen/audited.json")
    if total(test) != sum(result["correct"]):
        raise ValueError("Score mismatch")
    bind(o / "test.json", result)
    status("verified", correct=total(test))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gym", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--bench", choices=BENCH, action="append")
    args = p.parse_args()
    root = args.output.resolve()
    gym = args.gym.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.workers < 1 or not os.environ.get("OPENAI_API_KEY"):
        p.error("Model credentials and positive workers required")
    os.environ.update(AGENTS_GYM_LLM_BACKEND="langchain", PYTHONUNBUFFERED="1")
    benches = list(
        dict.fromkeys(args.bench or ["aime_2025_agent", "hotpotqa", "hover"])
    )
    bind(root / "schedule.json", benches)

    def run(b):
        out = root / "cells" / b
        out.mkdir(parents=True, exist_ok=True)
        if (out / "test.json").exists():
            return
        preflight(gym, b, root)
        g = Gym(gym, out, b, args.workers)
        for i in range(9):
            try:
                return optimize(root, g, b)
            except ProviderOutage:
                if i == 8:
                    raise
                time.sleep(min(20 * 2**i, 300))

    with ThreadPoolExecutor(2) as pool:
        futures = {b: pool.submit(run, b) for b in benches}
        errors = []
        for b, f in futures.items():
            try:
                f.result()
            except Exception as e:
                save(
                    root / "cells" / b / "failure.json",
                    dict(error=type(e).__name__, detail=str(e)[:300]),
                )
                errors.append((b, str(e)[:300]))
        if errors:
            raise RuntimeError(errors)


if __name__ == "__main__":
    main()
