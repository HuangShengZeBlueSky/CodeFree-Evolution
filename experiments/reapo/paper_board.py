"""Offline, self-refreshing leaderboard and call inspector. Never expose credentials."""

import csv
import io
import json
import time
from study import HERE, MODEL, BENCH, PAPER, RELEASES
from suite import atomic_text, encoded, read


def maybe(path, default=None):
    return read(path) if path.is_file() else default


def attach_reference(root, reference):
    """Write an optional, display-only projection. No benchmark inputs or prompts."""
    audit = read(reference / "results/audit.json")
    receipts = {
        (r["benchmark"], r["method"]): r for r in audit["cells"] if r["verified"]
    }
    out = []
    seen = set()
    for row in read(reference / "results/scores.json"):
        b, m = row["bench"], row["method"]
        if row["status"] != "verified":
            continue
        if (b, m) in seen or (b, m) not in receipts:
            raise ValueError("Reference results must have unique verified receipts")
        test = "published-" + m if m in RELEASES else "test-frozen"
        proof = receipts[b, m]["panels"][test]
        if (
            row["total"] != 5 * BENCH[b][2]
            or proof["positions"] != row["total"]
            or proof["correct"] != row["repeat"]
            or sum(row["repeat"]) != row["correct"]
        ):
            raise ValueError("Reference score disagrees with verified results")
        seen.add((b, m))
        out.append(
            {
                k: row[k]
                for k in (
                    "bench",
                    "method",
                    "correct",
                    "total",
                    "proposals",
                    "selected",
                    "protocol",
                )
            }
        )
    if not out:
        raise ValueError("Reference has no verified rows")
    target = root / "reference-scores.json"
    if target.exists() and read(target) != out:
        raise ValueError("Use a separate output directory for a different reference")
    atomic_text(target, encoded(out))


def build(root):
    tasks = read(root / "schedule.json")
    receipts = maybe(root / "results/audit.json", {}).get("cells", [])
    receipts = {(x["benchmark"], x["method"]): x for x in receipts if x["verified"]}
    entries = []
    for b, versions in tasks.items():
        previous = {
            x["method"]: float(x["score_percent"])
            for x in csv.DictReader(
                (HERE / "artifacts/rolling-v2.1" / b / "leaderboard.csv")
                .read_text()
                .splitlines()
            )
        }
        for m in versions:
            cell = root / "cells" / b / m
            state = maybe(cell / "state.json", {"status": "queued"})
            n = BENCH[b][2]
            released = m in RELEASES
            label = "published-" + m if released else "test-frozen"
            f = maybe(cell / "frozen.json")
            row = dict(
                bench=b,
                method=m,
                status=state["status"],
                updated=state.get("updated"),
                note=state.get("reason"),
                paper=PAPER[b][RELEASES.index(m)] if released else None,
                previous=previous.get(m),
                total=5 * n,
                correct=None,
                score=None,
                repeat=None,
                rounds=[],
                validation=[],
                frozen=f,
                progress=[],
                tokens=[0, 0],
                calls=[],
                source=str(cell),
            )
            if state["status"] == "verified":
                a = read(cell / "evals" / label / "audited.json")
                expected = m if released else "cf-" + f["id"] + "-test"
                if (
                    a["n"] != n
                    or a["version"] != expected
                    or a["repeats"] != 5
                    or len(a["correct"]) != 5
                    or any(type(v) != int or not 0 <= v <= n for v in a["correct"])
                ):
                    raise ValueError("Invalid audited result")
                row.update(
                    correct=sum(a["correct"]),
                    score=round(100 * sum(a["correct"]) / (5 * n), 3),
                    repeat=a["correct"],
                )
            if not released:
                row["rounds"] = [
                    read(x) for x in sorted(cell.glob("rounds/*/score.json"))
                ] or maybe(cell / "trials.json", [])
                row["validation"] = [
                    read(x) for x in sorted(cell.glob("validation/*.json"))
                ]
                if m.startswith("reapo-") and not row["rounds"]:
                    row["rounds"] = [
                        dict(
                            round=int(x.parent.name[-3:]),
                            correct=round(read(x)["score"] * BENCH[b][0]),
                        )
                        for x in sorted(
                            (root / "search" / b).glob(
                                "gym/tmp_react_optimizer_*/round_*/round_stats.json"
                            )
                        )
                        if read(x).get("score") is not None
                    ]
                for path in sorted(cell.glob("rounds/*/decision.json")):
                    r = read(path)
                    for trial in row["rounds"]:
                        if trial["round"] == r["round"]:
                            trial["decision"] = r
                for r in range(1, 6):
                    for kind in ("monitor", "attribute", "revise"):
                        sub = cell / f"rounds/r{r}" / kind
                        if not sub.is_dir():
                            continue
                        for req in sorted(sub.glob("call-*/request.json")):
                            res = maybe(req.parent / "response.json", {})
                            u = res.get("usage") or {}
                            row["tokens"][0] += u.get("prompt_tokens", 0)
                            row["tokens"][1] += u.get("completion_tokens", 0)
                            row["calls"].append(
                                dict(
                                    round=r,
                                    role=kind,
                                    call=req.parent.name,
                                    model=res.get("model"),
                                    usage=u,
                                    result=(
                                        maybe(sub / "result.json")
                                        if not (req.parent / "invalid.json").exists()
                                        else None
                                    ),
                                    request=read(req),
                                    response=(res.get("choices") or [{}])[0]
                                    .get("message", {})
                                    .get("content"),
                                )
                            )
            for path in sorted(
                cell.glob("requests/*.json"), key=lambda p: p.stat().st_mtime
            ):
                req = read(path)
                folder = cell / "evals" / path.stem
                size = len(req["names"]) * req["repeats"]
                ok = (folder / "audited.json").exists()
                done = (
                    size
                    if ok
                    else sum(1 for _ in folder.glob("**/run_*/results/*.json"))
                )
                row["progress"].append(
                    dict(name=path.stem, done=done, n=size, audited=ok)
                )
            audit = receipts.get((b, m), {}) if state["status"] == "verified" else {}
            row["proposals"] = (
                None if released else sum(t["round"] > 0 for t in row["rounds"])
            )
            row["training_positions"] = (
                None if released else len(row["rounds"]) * BENCH[b][0]
            )
            row["selected"] = f["id"] if f else None
            row["protocol"] = maybe(cell / "plan.json", {}).get("protocol")
            row["test_errors"] = (
                audit.get("panels", {}).get(label, {}).get("recorded_errors")
            )
            row["without_overlap"] = audit.get("selected_without_val_057")
            entries.append(row)
    return entries


def publish(root):
    rows = build(root)
    out = root / "results"
    brief = [
        {
            k: v
            for k, v in r.items()
            if k
            not in ("calls", "source", "frozen", "rounds", "validation", "progress")
        }
        for r in rows
    ]
    for b in {r["bench"] for r in rows}:
        f = io.StringIO()
        w = csv.DictWriter(f, fieldnames=list(brief[0]))
        w.writeheader()
        w.writerows(r for r in brief if r["bench"] == b)
        atomic_text(out / b / "leaderboard.csv", f.getvalue())
    atomic_text(out / "scores.json", encoded(brief))
    data = json.dumps(
        dict(
            rows=rows,
            reference=maybe(root / "reference-scores.json", []),
            when=time.time(),
            solver=MODEL,
            prior={
                b: {
                    x["method"]: x["score_percent"]
                    for x in csv.DictReader(
                        (HERE / "artifacts/rolling-v2.1" / b / "leaderboard.csv")
                        .read_text()
                        .splitlines()
                    )
                }
                for b in BENCH
            },
        ),
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    atomic_text(
        out / "index.html",
        (HERE / "paper_board.html").read_text().replace("__PAYLOAD__", data),
    )
