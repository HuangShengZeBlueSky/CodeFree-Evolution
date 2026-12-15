"""Five passes of three-way prompt competition. Reuse only prior validation winners."""

import argparse, fcntl, json, os, random, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from study import BENCH, HERE, MODEL, OPT, RELEASE
from suite import prepare, atomic_text, encoded, read


def batches(b):
    return 15 if b == "aime_2025_agent" else 30


def budget(b, seeds):
    n, v, t = BENCH[b]
    return dict(
        epochs=5,
        batch=batches(b),
        steps=5 * n // batches(b),
        candidates=15 * n // batches(b),
        train=20 * n,
        validation_ceiling=(1 + seeds + 5 + 4) * v,
        test=t * 5,
    )


def choose(parent, contenders, hidden):
    def key(scores):
        return sum(scores[k] for k in hidden), sum(scores.values())

    g, t = key(parent)
    valid = [i for i, s in enumerate(contenders) if key(s)[0] >= g and key(s)[1] > t]
    return (
        max(valid, key=lambda i: (sum(contenders[i].values()), key(contenders[i])[0]))
        if valid
        else None
    )


def frozen_seeds(paths, b):
    seeds = {}
    for i, path in enumerate(paths, 1):
        f = read(path / "cells" / b / "codefree-terra/frozen.json")
        if (
            f["solver"] != MODEL
            or f["optimizer"] != OPT
            or f["benchmark"] != b
            or f["val_n"] != BENCH[b][1]
        ):
            raise ValueError("Incompatible warm start")
        seeds[f"seed{i}"] = {
            k: f[k] for k in ("candidate", "val_correct", "val_n", "id")
        }
    return seeds


def worker(args, b):
    from gym_adapter import Gym, bind, save, load
    from terra_roles import invoke, card
    from loop import role_input
    from paper import preflight
    from transport import ProviderOutage

    out = args.output / "cells" / b
    out.mkdir(parents=True, exist_ok=True)

    def status(stage, **kwargs):
        save(out / "status.json", dict(stage=stage, at=time.time(), **kwargs))
        print(time.strftime("%T"), b, stage, kwargs, flush=True)

    def retry(fn, stage):
        for n in range(10):
            try:
                return fn()
            except ProviderOutage:
                if n == 9:
                    raise
                status("retry", label=stage, attempt=n + 1)
                time.sleep(min(180, 10 * 2**n))

    try:
        preflight(args.gym, b, args.output)
        g = Gym(args.gym, out, b, args.workers)
        train = g.rows("train")
        val = g.rows("val")
        task = read(HERE / "skills/terra/tasks.json")[b]
        sk = {
            k: (HERE / "skills/race" / k / "SKILL.md").read_text()
            for k in ("monitor", "attribute", "revise")
        }
        seeds = frozen_seeds(args.seed_run, b)
        cfg = {"base": g.baseline(), **{k: v["candidate"] for k, v in seeds.items()}}
        parent = max(seeds, key=lambda k: seeds[k]["val_correct"]) if seeds else "base"
        size = batches(b)
        bind(
            out / "plan.json",
            dict(
                task=task,
                skills=sk,
                seeds=seeds,
                start=parent,
                optimizer=OPT,
                solver=MODEL,
                budget=budget(b, len(seeds)),
                seed=712,
            ),
        )
        for k, v in cfg.items():
            bind(out / "candidates" / (k + ".json"), v)

        def evaluate(label, ident, split, names, repeats=1):
            version = g.register(ident, cfg[ident], split)
            if not (out / "evals" / label / "audited.json").exists():
                status("evaluating", label=label, version=ident, n=len(names) * repeats)
            return retry(lambda: g.evaluate(label, version, names, repeats), label)

        def count(rec):
            return sum(v[0] for v in rec.values())

        def run(name, ident):
            return evaluate(name, ident, "train", batch)

        def scores(rec):
            return {k: v[0] for (k, _), v in rec.items()}

        history = []
        endpoints = []
        for epoch in range(1, 6):
            order = sorted(train)
            random.Random(712 + epoch).shuffle(order)
            for offset in range(0, len(order), size):
                step = len(history) + 1
                name = f"e{epoch}-b{1+offset//size}"
                rd = out / "batches" / name
                batch = order[offset : offset + size]
                discovery = batch[: size * 3 // 5]
                hidden = batch[len(discovery) :]
                bind(
                    rd / "split.json",
                    dict(discovery=discovery, hidden=hidden, parent=parent),
                )
                before = run(name + "-parent", parent)
                packet = dict(
                    **task,
                    round=step,
                    epoch=epoch,
                    parent=cfg[parent],
                    protocol="race",
                    panel={k: card(train[k], before[k, 1]) for k in discovery},
                    history=history[-3:],
                )

                def call(role, x):
                    folder = rd / role
                    if not (folder / "result.json").exists():
                        status("optimizing", label=name, role=role)
                    return retry(lambda: invoke(role, folder, sk[role], x), role)

                monitor = call("monitor", role_input("monitor", packet, "paired"))
                if len(monitor["failures"]) > 5 or len(monitor["controls"]) > 3:
                    raise ValueError("Panel too large")
                focus = role_input("attribute", dict(packet, monitor=monitor), "paired")
                dx = call("attribute", focus)
                proposed = call("revise", dict(focus, diagnosis=dx))["proposals"]
                ids = []
                outcomes = []
                for i, x in enumerate(proposed, 1):
                    ident = name + f"-c{i}"
                    ids.append(ident)
                    cfg[ident] = {**cfg[parent], **x["edits"]}
                    bind(out / "candidates" / (ident + ".json"), cfg[ident])
                    outcomes.append(scores(run(ident, ident)))
                old = scores(before)
                idx = choose(old, outcomes, hidden)
                winner = parent if idx is None else ids[idx]

                def summary(x):
                    return [sum(x.values()), sum(x[k] for k in hidden)]

                record = dict(
                    batch=name,
                    parent=parent,
                    before=summary(old),
                    candidates=[
                        dict(
                            id=k,
                            score=summary(s),
                            modules=list(x["edits"]),
                            reason=x["reason"],
                        )
                        for k, s, x in zip(ids, outcomes, proposed)
                    ],
                    retained=winner,
                )
                bind(rd / "decision.json", record)
                history.append(record)
                parent = winner
            endpoints.append(parent)
            bind(out / f"epoch-{epoch}.json", dict(endpoint=parent))
        # No validation data is used by the three roles. Compare distinct epoch endpoints only.
        pool = []
        for k in ["base", *seeds, *endpoints]:
            if not any(cfg[k] == cfg[o] for o in pool):
                pool.append(k)
        first = {k: count(evaluate("val-" + k, k, "val", val)) for k in pool}
        finalists = sorted(pool, key=lambda k: -first[k])[:2]
        total = {
            k: first[k] + count(evaluate("confirm-" + k, k, "val", val, 2))
            for k in finalists
        }
        best = max(finalists, key=lambda k: total[k])
        bind(
            out / "frozen.json",
            dict(
                benchmark=b,
                id=best,
                candidate=cfg[best],
                val_correct=total[best],
                val_n=3 * len(val),
                first=first,
                confirmation=total,
                optimizer=OPT,
                solver=MODEL,
            ),
        )
        test = evaluate("test-frozen", best, "test", g.rows("test"), 5)
        result = load(out / "evals/test-frozen/audited.json")
        if sum(result["correct"]) != count(test):
            raise ValueError("Test mismatch")
        bind(out / "test.json", result)
        status("verified", score=count(test))
    except Exception as exc:
        status("failed", error=type(exc).__name__, detail=str(exc)[:220])
        raise


def board(root):
    import html

    pieces = [
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="45"><meta name=viewport content="width=device-width,initial-scale=1"><title>CodeFree · 三候选竞赛</title><style>body{font:16px/1.65 system-ui;max-width:1100px;margin:30px auto;padding:0 4%;background:#f5f6f1;color:#153c38}section{background:white;border:1px solid #d3ded8;padding:16px;margin:14px 0;border-radius:12px;overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:left}th,td{padding:7px;border-bottom:1px solid #dde6e3}b{color:#007365}small{color:#526f69}</style><h1>CodeFree · 三候选竞赛</h1><small>'
        + time.strftime("%F %T")
        + "　GPT-6.1 Terra 优化 · GPT-4.1 Mini 求解 · 每 45 秒刷新</small><p>每批评测父版与三个候选。分数显示整批答对数 / 隐藏部分答对数。候选整批严格增加且隐藏部分不退步才有资格晋升。只用验证选拔，冻结测试五遍。</p>"
    ]
    for b in read(root / "schedule.json"):
        o = root / "cells" / b

        def get(f):
            return read(o / f) if (o / f).exists() else {}

        st = get("status.json")
        dec = [read(p) for p in sorted(o.glob("batches/*/decision.json"))]
        prog = (
            st.get("stage", "queued")
            + " "
            + str(st.get("label", ""))
            + " "
            + str(st.get("role", ""))
        )
        if st.get("stage") == "evaluating":
            prog += f"　{len(list((o/'evals'/st['label']).glob('**/results/*.json')))}/{st['n']}"
        test = get("test.json")
        freeze = get("frozen.json")
        pieces.append(
            f"<section><h2>{b}　{len(dec)}/{budget(b,0)['steps']} 批</h2><b>{html.escape(prog)}</b>"
        )
        if freeze:
            pieces.append(
                f"<p>冻结 {freeze['id']}　验证 {freeze['val_correct']}/{freeze['val_n']}</p>"
            )
        if test:
            pieces.append(
                f"<p>测试 {sum(test['correct'])*20/test['n']:.2f}%　{test['correct']}</p>"
            )
        pieces.append(
            "<table><tr><th>批次</th><th>父版</th><th>局部修改</th><th>替代方案</th><th>精简重写</th><th>保留</th></tr>"
        )
        for d in dec[::-1]:
            pieces.append(
                "<tr>"
                + "".join(
                    "<td>" + html.escape(str(x)) + "</td>"
                    for x in [
                        d["batch"],
                        d["before"],
                        *[c["score"] for c in d["candidates"]],
                        d["retained"],
                    ]
                )
                + "</tr>"
            )
        pieces.append("</table></section>")
    atomic_text(root / "index.html", "".join(pieces))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path.home() / "codefree-race")
    p.add_argument("--seed-run", type=Path, action="append", default=[])
    p.add_argument("--bench", choices=BENCH, action="append")
    p.add_argument(
        "--gym", type=Path, default=Path.home() / ".cache/codefree-evolution" / RELEASE
    )
    p.add_argument("--python", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--jobs", type=int, default=1)
    for k in ("plan", "report", "prepared"):
        p.add_argument("--" + k, action="store_true")
    a = p.parse_args()
    bs = list(dict.fromkeys(a.bench or BENCH))
    a.output = a.output.expanduser().resolve()
    a.gym = a.gym.expanduser().resolve()
    a.seed_run = [x.expanduser().resolve() for x in a.seed_run]
    if len(a.seed_run) > 2 or min(a.jobs, a.workers) < 1:
        p.error("Use up to two warm starts and positive concurrency")
    if a.plan:
        print(encoded({b: budget(b, len(a.seed_run)) for b in bs}))
        return
    if a.report:
        board(a.output)
        return
    if not os.getenv("OPENAI_API_KEY"):
        p.error("Set OPENAI_API_KEY")
    py = Path(os.path.abspath(a.python)) if a.python else a.gym / ".venv/bin/python"
    if not a.prepared:
        prepare(
            a.gym,
            py,
            bs,
            dict(os.environ, AGENTS_GYM_LLM_BACKEND="langchain"),
            bool(a.python),
        )
        os.execv(str(py), [str(py), str(HERE / "race.py"), *sys.argv[1:], "--prepared"])
    from gym_adapter import bind

    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "lock").open("a") as lock, ThreadPoolExecutor(a.jobs) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind(a.output / "schedule.json", bs)
        jobs = [pool.submit(worker, a, b) for b in bs]
        while not all(x.done() for x in jobs):
            board(a.output)
            time.sleep(15)
        board(a.output)
        for x in jobs:
            x.result()


if __name__ == "__main__":
    main()
