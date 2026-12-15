"""The training loop. No files, model client, benchmark names, validation or test access."""

HANDOFF = (("monitor", "monitor"), ("attribute", "diagnosis"), ("revise", "revision"))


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
    """Always include baseline and at most two distinct training proposals."""
    result = [trials[0]]
    for r in sorted(trials[1:], key=lambda t: (-t["correct"], t["round"])):
        if all(r["candidate"] != x["candidate"] for x in result):
            result.append(r)
        if len(result) == 3:
            break
    return result


def choose(values):
    return max(values, key=lambda r: (r["val_correct"], -r["round"]))


def role_input(role, packet, protocol):
    """The paired protocol sends detail only for selected cases after triage."""
    if protocol == "terra-1":
        return packet
    if protocol != "paired":
        raise ValueError("Unsupported protocol")
    if role == "monitor":

        def compact(card):
            out = {
                key: value
                for key, value in card.items()
                if key not in ("stage_outputs_in_order", "comparison")
            }
            if "comparison" in card:
                out["comparison"] = {
                    key: card["comparison"][key] for key in ("score", "version")
                }
            if isinstance(out.get("actual"), dict):
                out["actual"] = {
                    k: v for k, v in out["actual"].items() if k != "reasoning"
                }
            if isinstance(out.get("expected"), dict):
                out["expected"] = {
                    k: v for k, v in out["expected"].items() if k != "reasoning"
                }
            return out

        return {**packet, "panel": {k: compact(c) for k, c in packet["panel"].items()}}
    keep = packet["monitor"]["failures"] + packet["monitor"]["controls"]
    return {**packet, "panel": {k: packet["panel"][k] for k in keep}}


def training_contrasts(records, previous):
    """Summarize every training case, even when the role only opens a small subset."""
    counts = {"parent_only": 0, "other_only": 0, "both_correct": 0, "both_wrong": 0}
    if previous is None:
        return {}
    for key, (now, _) in records.items():
        then = previous[key][0]
        bucket = (
            ("both_correct" if now else "both_wrong")
            if now == then
            else ("parent_only" if now else "other_only")
        )
        counts[bucket] += 1
    return counts


def evolve(
    task, base, names, measure, sample, ask, observe, *, protocol="terra-1", rounds=5
):
    """A proposal can lose, while its evidence remains available to the next round."""

    def run(step, candidate):
        ident = f"r{step}" if step else "base"
        records = measure(ident, candidate)
        if set(records) != {(k, 1) for k in names} or any(
            v[0] not in (0, 1) for v in records.values()
        ):
            raise ValueError("Incomplete or invalid training evaluation")
        return (
            dict(
                round=step,
                id=ident,
                correct=sum(v[0] for v in records.values()),
                candidate=candidate,
            ),
            records,
        )

    current, records = run(0, base)
    observe(0, "score", current)
    trials = [current]
    previous = None
    history = []
    for step in range(1, rounds + 1):
        packet = dict(
            **task,
            round=step,
            parent=current["candidate"],
            train_correct=current["correct"],
            n=len(names),
            strategy=strategy(step, history),
            history=list(history),
            panel=sample(records, step, previous),
        )
        if protocol == "paired":
            packet["protocol"] = protocol
            packet["parent_version"] = current["id"]
            packet["training_contrast"] = training_contrasts(records, previous)
            packet["module_characters"] = {
                k: len(v) for k, v in current["candidate"].items()
            }
        if protocol == "paired" and history:
            last = history[-1]
            other = last["parent"] if last["accepted"] else f"r{last['round']}"
            for c in packet["panel"].values():
                c["comparison"]["version"] = other
        observe(step, "panel", packet)
        for role, key in HANDOFF:
            output = ask(step, role, role_input(role, packet, protocol))
            packet = {**packet, key: output}
        edit = packet["revision"]
        trial, new = run(step, {**current["candidate"], **edit["edits"]})
        trials.append(trial)
        repaired = [k for k in names if new[k, 1][0] > records[k, 1][0]]
        broken = [k for k in names if new[k, 1][0] < records[k, 1][0]]
        accepted = trial["correct"] > current["correct"]
        decision = dict(
            round=step,
            parent=current["id"],
            parent_correct=current["correct"],
            correct=trial["correct"],
            accepted=accepted,
            fixed=repaired,
            regressed=broken,
            cited_fixed=sorted(set(repaired) & set(packet["diagnosis"]["cases"])),
            controls_lost=sorted(set(broken) & set(packet["monitor"]["controls"])),
            edits=edit["edits"],
            prediction=packet["diagnosis"]["prediction"],
            reason=edit["reason"],
            risk=edit["risk"],
        )
        observe(step, "decision", decision)
        observe(step, "score", trial)
        history.append(
            {k: v for k, v in decision.items() if k not in ("fixed", "regressed")}
        )
        if accepted:
            previous, records, current = records, new, trial
        else:
            previous = new
    return trials
