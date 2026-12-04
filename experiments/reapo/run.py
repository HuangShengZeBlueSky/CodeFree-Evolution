"""Five rolling training epochs with discovery evidence, a blind batch check and validation selection."""

import argparse
import fcntl
import json
import yaml
import random
import subprocess
import sys
from transport import ProviderOutage
from pathlib import Path

from gym_adapter import Gym, bind, evidence, load, save
from study import BENCH, HERE, MODEL, RELEASE, RELEASES
from roles import role


def schedule(names, size, seed):
    epochs = []
    for e in range(5):
        ordered = sorted(names)
        random.Random(seed + e).shuffle(ordered)
        epochs.append([ordered[i : i + size] for i in range(0, len(ordered), size)])
    return epochs


def score(records):
    return sum(x[0] for x in records.values())


def decide(before, after, guard, report):
    def delta(names):
        return sum(after[k, 1][0] - before[k, 1][0] for k in names)

    return dict(
        repaired_evidence=delta(set(report["failures"])) > 0,
        preserved_controls=delta(set(report["controls"])) == 0,
        improved_guard=delta(guard) > 0,
        preserved_batch=score(after) >= score(before),
    )


def rolling(gym, args, skills):
    out = gym.out
    train = gym.rows("train")
    val = gym.rows("val")
    batches = schedule(
        train,
        args.batch_size or (15 if gym.bench == "aime_2025_agent" else 30),
        args.seed,
    )
    bind(
        out / "plan.json",
        dict(
            epochs=batches,
            validation=list(val),
            seed=args.seed,
            model=MODEL,
            skills=skills,
            official_release=RELEASE,
            loop_version="2.1",
            benchmark=gym.bench,
        ),
    )
    base = gym.baseline()
    bind(out / "candidates/base.json", base)

    def config(i):
        return load(out / "candidates" / (i + ".json"))

    def evaluate(i, split, names, label, repeats=1):
        return gym.evaluate(label, gym.register(i, config(i), split), names, repeats)

    def validation(i):
        return score(evaluate(i, "val", val, "val-" + i))

    best = "base"
    best_val = None
    history = []
    for e, epoch in enumerate(batches, 1):
        parent = best
        for b, names in enumerate(epoch, 1):
            batch = f"e{e:02}-b{b:02}"
            rd = out / "batches" / batch
            decision = rd / "decision.json"
            if decision.exists():
                record = load(decision)
                if record["parent"] != parent:
                    raise ValueError("Inconsistent batch checkpoint")
            else:
                guard = names[-max(1, len(names) // 3) :]
                discovery = names[: -len(guard)]
                current = config(parent)
                before = evaluate(parent, "train", names, batch + "-parent")
                cards = {k: evidence(train[k], before[k, 1]) for k in discovery}
                paths = {k: before[k, 1][1] for k in discovery}
                record = dict(
                    batch=batch,
                    parent=parent,
                    retained=parent,
                    n=len(names),
                    parent_score=score(before),
                    decision="skip",
                    guard=guard,
                    discovery=discovery,
                )
                if sum(c["score"] == 0 for c in cards.values()) >= 2:
                    report = role(
                        "attribute",
                        rd / "attribute",
                        skills["attribute"],
                        current,
                        cards,
                        paths,
                        history[-4:],
                    )
                    record["reason"] = report["reason"]
                    if report["action"] == "edit":
                        edit = role(
                            "revise",
                            rd / "revise",
                            skills["revise"],
                            current,
                            cards,
                            paths,
                            history[-4:],
                            report,
                        )
                        record["reason"] = edit["reason"]
                        if edit["action"] == "edit":
                            candidate = dict(current)
                            candidate.update(
                                {x["module"]: x["instruction"] for x in edit["edits"]}
                            )
                            bind(out / "candidates" / (batch + ".json"), candidate)
                            after = evaluate(
                                batch, "train", names, batch + "-candidate"
                            )
                            checks = decide(before, after, guard, report)
                            accept = all(checks.values())
                            record.update(
                                candidate=batch,
                                candidate_score=score(after),
                                checks=checks,
                                guard_parent=sum(before[k, 1][0] for k in guard),
                                guard_child=sum(after[k, 1][0] for k in guard),
                                decision="promote" if accept else "reject",
                                retained=batch if accept else parent,
                            )
                else:
                    record["reason"] = "Fewer than two discovery failures"
                save(decision, record)
            parent = record["retained"]
            history.append(
                {
                    k: record[k]
                    for k in (
                        "batch",
                        "decision",
                        "reason",
                        "parent_score",
                        "candidate_score",
                        "checks",
                    )
                    if k in record
                }
            )
        if best_val is None:
            best_val = validation(best)
        value = validation(parent)
        if value > best_val:
            best = parent
            best_val = value
        save(
            out / f"epoch-{e}.json",
            dict(
                epoch=e,
                train_positions=sum(map(len, epoch)),
                epoch_parent=parent,
                val_correct=value,
                val_n=len(val),
                retained=best,
                retained_val_correct=best_val,
            ),
        )
    freeze = dict(
        benchmark=gym.bench,
        version=best,
        validation_correct=best_val,
        validation_n=len(val),
        candidate=config(best),
    )
    bind(out / "frozen.json", freeze)
    if not args.train_only:
        rows = gym.rows("test")
        final = evaluate(best, "test", rows, "test-frozen", 5)
        save(
            out / "test.json",
            dict(
                version=best,
                n=len(rows),
                repeats=5,
                correct=score(final),
                per_run=[sum(final[k, i][0] for k in rows) for i in range(1, 6)],
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "reproduce", "replay", "plan"])
    p.add_argument(
        "--gym",
        type=Path,
        required=True,
        help="Initialized official agents-gym-core v1.0.0 checkout",
    )
    p.add_argument("--bench", choices=BENCH, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--batch-size", type=int, help="Training batch size; defaults 30/30/15"
    )
    p.add_argument("--seed", type=int, default=41)
    p.add_argument(
        "--train-only", action="store_true", help="Stop after validation selection"
    )
    p.add_argument(
        "--versions",
        nargs="+",
        choices=RELEASES,
        help="Author versions for reproduce; default ReAPO",
    )
    p.add_argument(
        "--candidate",
        type=Path,
        help="Candidate JSON for replay; defaults to our released v1",
    )
    p.add_argument(
        "--from-reapo-run",
        type=Path,
        help="Replay the author optimizer's best evaluated prompt snapshot",
    )
    args = p.parse_args()
    if args.candidate and args.from_reapo_run:
        p.error("Choose one candidate source")
    if (args.candidate or args.from_reapo_run) and args.action != "replay":
        p.error("Use replay to evaluate a candidate")
    if args.workers < 1:
        p.error("workers must be positive")
    n = BENCH[args.bench][0]
    if args.batch_size is not None and (
        args.batch_size < 6 or args.batch_size > n or n % args.batch_size
    ):
        p.error(
            "Choose a divisor of the training size between 6 and the full training size"
        )
    source = args.gym.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "plan":
            f = (
                source
                / "src/agents_gym_core/agents"
                / args.bench
                / "evaluations/eval-sets"
            )
            stem = {
                "hotpotqa": "hotpotqa",
                "hover": "hover",
                "aime_2025_agent": "aime",
            }[args.bench]
            names = [
                r["name"]
                for r in load(f / ("evaluation-set-" + stem + "_train.json"))[
                    "evaluations"
                ]
            ]
            batches = schedule(
                names, args.batch_size or (15 if n == 45 else 30), args.seed
            )
            print(
                json.dumps(
                    dict(
                        epochs=5,
                        batches_each=len(batches[0]),
                        train_positions=sum(len(x) for e in batches for x in e),
                    )
                )
            )
            return
        tag = subprocess.check_output(
            ["git", "-C", str(source), "describe", "--tags", "--exact-match", "HEAD"],
            text=True,
        ).strip()
        if tag != RELEASE:
            p.error(f"Expected official release v1.0.0, got {tag}")
        bind(
            out / "experiment.json",
            dict(action=args.action, benchmark=args.bench, release=tag, model=MODEL),
        )
        gym = Gym(source, out, args.bench, args.workers)
        if args.action == "train":
            skills = {
                k: (HERE / "skills" / k / "SKILL.md").read_text()
                for k in ("monitor", "attribute", "revise")
            }
            rolling(gym, args, skills)
        elif args.action == "replay":
            extra = {}
            if args.from_reapo_run:
                selected = load(args.from_reapo_run / "best_round.json")
                snapshot = args.from_reapo_run / selected["round"] / "evaluated_prompts"
                cfg = yaml.safe_load((gym.agent / "agent.yaml").read_text())["agent"]

                def saved(ref):
                    return (snapshot / ref.removeprefix("core::")).read_text()

                slots = cfg.get("signature_prompts") or {"solve": cfg["system_prompt"]}
                prompts = {k: saved(v) for k, v in slots.items()}
                extra = {
                    k: saved(cfg[k])
                    for k in ("user_prompt", "system_prompt")
                    if k in cfg
                }
                bind(out / "selection.json", selected)
            else:
                c = load(
                    args.candidate or HERE / "artifacts/v1" / (args.bench + ".json")
                )
                prompts = c.get("candidate", c)
                if "candidate" in c:
                    extra = c.get("extra_prompts", {})
            bind(out / "candidate.json", dict(candidate=prompts, extra_prompts=extra))
            gym.evaluate(
                "replay",
                gym.register("replay", prompts, "test", extra),
                gym.rows("test"),
                5,
            )
        else:
            versions = args.versions or [RELEASES[-1]]
            if args.bench == "aime_2025_agent":
                versions = list(
                    dict.fromkeys(
                        RELEASES[3] if v == RELEASES[4] else v for v in versions
                    )
                )
            bind(out / "versions.json", versions)
            for v in versions:
                gym.evaluate("published-" + v, v, gym.rows("test"), 5)


if __name__ == "__main__":
    try:
        main()
    except ProviderOutage as exc:
        print(exc, file=sys.stderr)
        sys.exit(75)
