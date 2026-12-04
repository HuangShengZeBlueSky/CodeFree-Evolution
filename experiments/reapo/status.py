"""Read search progress from durable experiment records. No model calls."""

import argparse
import json
from pathlib import Path


def status(out):
    def read(p):
        return json.loads(p.read_text()) if p.is_file() else None

    plan = read(out / "plan.json")
    if not plan:
        return {"output": str(out), "state": "waiting for initialization"}
    decisions = [read(p) for p in sorted(out.glob("batches/*/decision.json"))]
    epochs = [read(p) for p in sorted(out.glob("epoch-*.json"))]
    requests = sorted(
        (out / "requests").glob("*.json"), key=lambda p: p.stat().st_mtime
    )
    latest = None
    if requests:
        p = requests[-1]
        request = read(p)
        folder = out / "evals" / p.stem
        latest = dict(
            label=p.stem,
            expected=len(request["names"]) * request["repeats"],
            scored=sum(1 for _ in folder.glob("**/run_*/results/*.json")),
            audited=(folder / "audited.json").exists(),
        )
    roles = sorted(out.glob("batches/*/*/tools.jsonl"), key=lambda p: p.stat().st_mtime)
    return dict(
        benchmark=plan["benchmark"],
        batches_done=len(decisions),
        batches_planned=sum(map(len, plan["epochs"])),
        epochs_done=len(epochs),
        promotions=sum(d["decision"] == "promote" for d in decisions),
        latest_evaluation=latest,
        last_decision=decisions[-1] if decisions else None,
        latest_role_log=str(roles[-1].relative_to(out)) if roles else None,
        validation=epochs,
        frozen=bool(read(out / "frozen.json")),
        test=read(out / "test.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    print(json.dumps(status(p.parse_args().output), ensure_ascii=False, indent=2))
