"""Recompute role contexts from saved training outputs with networking disabled by construction."""

from loop import evolve
from terra_roles import invoke, panel, OPT
from study import MODEL, RELEASE
from suite import read


def require(path, value):
    if read(path) != value:
        raise ValueError(f"Stored evidence does not match replay: {path}")


def check_deployed(cell, bench, trial):
    folder = (
        cell
        / "gym/src/agents_gym_core/agents"
        / bench
        / "prompts/codefree"
        / trial["id"]
    )
    for name, text in trial["candidate"].items():
        if (folder / (name + ".md")).read_text() != text:
            raise ValueError(f"Deployed instruction mismatch: {folder}/{name}")


def replay_ours(root, bench, spec, cell, records):
    plan = read(cell / "plan.json")
    protocol = plan["protocol"]
    task = {k: plan[k] for k in ("task", "execution_order")}
    roles = read(root / "protocol/skills.json")
    rows = {r["name"]: r for r in spec["splits"]["train"]}
    base = {k: v.strip() for k, v in spec["variants"]["baseline-test"].items()}
    if (
        plan["optimizer"] != OPT
        or plan["solver"] != MODEL
        or plan["release"] != RELEASE
        or plan["seed"] != 41
        or plan["rounds"] != 5
        or plan["training_ids"] != list(rows)
        or set(plan["execution_order"]) != set(base)
        or plan["skills"] != roles
    ):
        raise ValueError(f"Invalid training plan {cell}")
    calls = []

    def measure(ident, candidate):
        require(cell / "candidates" / (ident + ".json"), candidate)
        check_deployed(cell, bench, dict(id=ident, candidate=candidate))
        return records["train-" + ident]

    def ask(step, role, context):
        folder = cell / "rounds" / f"r{step}" / role
        reply = invoke(role, folder, roles[role], context, offline=True)
        calls.append(len(list(folder.glob("call-*/response.json"))))
        return reply

    def sample(current, step, prior):
        return panel(rows, current, step, prior, paired=protocol == "paired")

    def observe(step, name, data):
        require(cell / "rounds" / f"r{step}" / (name + ".json"), data)

    trials = evolve(
        task, base, list(rows), measure, sample, ask, observe, protocol=protocol
    )
    require(cell / "trials.json", trials)
    return {
        "protocol": protocol,
        "handoffs": len(calls),
        "responses": sum(calls),
        "corrections": sum(calls) - len(calls),
        "proposals": len(trials) - 1,
        "positions": len(trials) * len(rows),
    }


def replay_reapo(root, bench, spec):
    """Check actual full training evaluations, not the free-form optimizer summary."""
    paths = list(
        (root / "search" / bench / "gym").glob("tmp_react_optimizer_*/best_round.json")
    )
    if len(paths) != 1:
        raise ValueError(f"Expected one frozen ReAPO search for {bench}")
    search = paths[0].parent
    names = {r["name"] for r in spec["splits"]["train"]}
    sessions = [read(f) for f in (search / "sessions").glob("*.json")]
    if not sessions or any(
        s["optimizer_model"] != OPT or s["model"] != MODEL for s in sessions
    ):
        raise ValueError("ReAPO model mismatch")
    trials = []
    total_positions = 0
    for f in sorted(search.glob("round_*/round_stats.json")):
        stats = read(f)
        i = int(f.parent.name[-3:])
        if (
            i != len(trials)
            or i > 5
            or stats["model"] != MODEL
            or stats["datapoints"] != len(names)
        ):
            raise ValueError(f"ReAPO sequence mismatch {f}")
        folder = search.parent / "experiments" / stats["experiment_name"]
        scored = [read(x) for x in folder.glob("**/run_*/results/*.json")]
        if (
            len(scored) != len(names)
            or {s["datapoint_name"] for s in scored} != names
            or any(s["score"] not in (0, 1) for s in scored)
        ):
            raise ValueError(f"ReAPO training coverage {f}")
        count = int(sum(x["score"] for x in scored))
        if abs(count / len(names) - stats["score"]) > 0.0001:
            raise ValueError(f"ReAPO training mismatch {f}")
        snapshots = f.parent / "evaluated_prompts/prompts"
        candidate = {
            k: (
                snapshots / ("system_prompt.md" if k == "solve" else k + ".md")
            ).read_text()
            for k in spec["variants"]["baseline-test"]
        }
        trials.append(dict(id=f"r{i}", round=i, correct=count, candidate=candidate))
        total_positions += len(scored)
    if (
        not trials
        or read(paths[0])["round"]
        != "round_%03d" % max(trials, key=lambda t: t["correct"])["round"]
    ):
        raise ValueError("ReAPO best round mismatch")
    return trials, dict(
        proposals=len(trials) - 1,
        positions=total_positions,
        budget_used=len(trials) == 6,
        shared_search=True,
    )
