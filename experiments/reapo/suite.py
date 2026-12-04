"""Prepare, run and export the three-benchmark study with one command."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import html
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from audit_loop import verify_loop
from study import BENCH, HERE, MODEL, PAPER, RELEASE, RELEASES, methods

UPSTREAM = "https://github.com/UiPath/agents-gym-core.git"
OURS = "codefree-three-skill"
FRESH = "reapo-fresh"
V1 = "codefree-v1"


def read(p):
    return json.loads(p.read_text())


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(text)
    os.replace(f.name, path)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def prepare(gym, python, benches, env, supplied):
    gym.parent.mkdir(parents=True, exist_ok=True)
    with (gym.parent / ("." + gym.name + ".setup.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not gym.exists():
            with tempfile.TemporaryDirectory(dir=gym.parent) as tmp:
                stage = Path(tmp) / "upstream"
                subprocess.run(
                    [
                        "git",
                        "clone",
                        "--branch",
                        RELEASE,
                        "--recurse-submodules",
                        UPSTREAM,
                        stage,
                    ],
                    env=dict(env, GIT_LFS_SKIP_SMUDGE="1"),
                    check=True,
                )
                stage.rename(gym)
        tag = subprocess.check_output(
            ["git", "-C", gym, "describe", "--tags", "--exact-match", "HEAD"], text=True
        ).strip()
        if tag != RELEASE:
            raise ValueError(f"Expected {RELEASE} in {gym}; found {tag}")
        if not supplied:
            uv = os.environ.get("UV") or shutil.which("uv")
            if not uv:
                raise RuntimeError(
                    "Install uv or supply an existing official environment with --python"
                )
            subprocess.run(
                [uv, "sync", "--locked", "--extra", "dspy", "--python", "3.12"],
                cwd=gym,
                env=dict(env, UV_PROJECT_ENVIRONMENT=str(gym / ".venv")),
                check=True,
            )
        if not python.is_file():
            raise FileNotFoundError(python)
        for b in benches:
            subprocess.run(
                [python.parent / "gym", "init", b],
                cwd=gym,
                env=dict(env, PYTHONPATH=str(gym / "src")),
                check=True,
            )


def audit_path(root, bench, method):
    cell = root / "cells" / bench / method
    if method == OURS:
        freeze = cell / "frozen.json"
        if not (cell / "test.json").is_file() or not freeze.is_file():
            return None
        summary = read(cell / "test.json")
        if summary["version"] != read(freeze)["version"]:
            raise ValueError(f"Freeze mismatch: {cell}")
        return cell / "evals/test-frozen" / "audited.json"
    label = "replay" if method in (FRESH, V1) else "published-" + method
    return cell / "evals" / label / "audited.json"


def export(root):
    """Write in-progress tables with blank pending scores, and traceable final artifacts."""
    rows = []
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for b, (_, _, n) in BENCH.items():
            for method in [*methods(b), V1, FRESH, OURS]:
                path = audit_path(root, b, method)
                paper = PAPER[b][RELEASES.index(method)] if method in RELEASES else None
                scheduled = (root / "cells" / b / method).exists() or (
                    root / "requested" / b / method
                ).exists()
                row = dict(
                    benchmark=b,
                    method=method,
                    status="pending" if scheduled else "not-scheduled",
                    correct=None,
                    total=n * 5,
                    paper_percent=paper,
                    delta_points=None,
                    score_percent=None,
                    correct_by_repeat=None,
                    evidence=None,
                )
                if path and path.is_file():
                    a = read(path)
                    per = a["correct"]
                    if (
                        a["n"] != n
                        or a["repeats"] != 5
                        or len(per) != 5
                        or any(
                            type(v) not in (int, float)
                            or not 0 <= v <= n
                            or v != int(v)
                            for v in per
                        )
                    ):
                        raise ValueError(f"Invalid verified result: {path}")
                    version = a["version"]
                    if method in RELEASES and version != method:
                        raise ValueError(f"Wrong version: {path}")
                    if method in (FRESH, V1) and version != "cf-replay-test":
                        raise ValueError(f"Wrong replay: {path}")
                    per = list(map(int, per))
                    if paper is not None:
                        row["delta_points"] = round(100 * sum(per) / (n * 5) - paper, 4)
                    if method == OURS:
                        cell = root / "cells" / b / method
                        t = read(cell / "test.json")
                        if (
                            version != "cf-" + t["version"] + "-test"
                            or t["per_run"] != per
                            or t["correct"] != sum(per)
                            or t["n"] != n
                            or t["repeats"] != 5
                        ):
                            raise ValueError(f"Test summary mismatch: {cell}")
                        verified_history = out / b / "training-audit.json"
                        if (
                            not verified_history.is_file()
                            or verified_history.stat().st_mtime
                            < (cell / "test.json").stat().st_mtime
                        ):
                            atomic_text(verified_history, encoded(verify_loop(cell)))
                        atomic_text(
                            out / b / "frozen.json", encoded(read(cell / "frozen.json"))
                        )
                    if method in (FRESH, V1):
                        cell = root / "cells" / b / method
                        for name in ("candidate.json", "selection.json"):
                            if (cell / name).is_file():
                                atomic_text(
                                    out / b / method / name, encoded(read(cell / name))
                                )
                    row.update(
                        status="verified",
                        correct=sum(per),
                        score_percent=round(100 * sum(per) / (n * 5), 4),
                        correct_by_repeat=per,
                        evidence=str(path.relative_to(root)),
                    )
                rows.append(row)
            buf = io.StringIO()
            wr = csv.DictWriter(buf, fieldnames=list(rows[-1]))
            wr.writeheader()
            wr.writerows(r for r in rows if r["benchmark"] == b)
            atomic_text(out / b / "leaderboard.csv", buf.getvalue())
        atomic_text(
            out / "scores.json",
            encoded({"official_release": RELEASE, "model": MODEL, "rows": rows}),
        )
        atomic_text(out / "index.html", leaderboard_html(rows))
    return rows


def leaderboard_html(rows):
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CodeFree benchmark results</title><style>body{font:16px/1.55 system-ui,sans-serif;color:#19393b;max-width:1040px;margin:auto;padding:32px 18px}table{width:100%;border-collapse:collapse}td,th{padding:7px;text-align:left;border-bottom:1px solid #d5e4e2}section{margin:30px 0;overflow:auto}a{color:#126758}th{background:#eff6f3}</style><h1>CodeFree benchmark results</h1><p>Verified five-repeat tests on GPT-4.1 Mini. Reference values come from <a href="https://arxiv.org/html/2611.36061v1#S5.T1">ReAPO Table 1</a>.</p>'
    ]
    scheduled = sum(r["status"] != "not-scheduled" for r in rows)
    verified = sum(r["status"] == "verified" for r in rows)
    parts.append(
        f"<p><strong>{verified} / {scheduled} scheduled cells verified.</strong></p>"
    )
    for b in BENCH:
        parts.append(
            f'<section><h2>{b}</h2><a href="{b}/leaderboard.csv">Download CSV</a><table><tr><th>Method</th><th>Test %</th><th>Correct / total</th><th>Paper %</th><th>Difference (pp)</th><th>Status</th></tr>'
        )
        for r in rows:
            if r["benchmark"] != b:
                continue
            values = [
                r["method"],
                r["score_percent"],
                f"{r['correct']} / {r['total']}" if r["correct"] is not None else None,
                r["paper_percent"],
                r["delta_points"],
                r["status"],
            ]
            parts.append(
                "<tr>"
                + "".join(
                    "<td>" + html.escape(str(v) if v is not None else "—") + "</td>"
                    for v in values
                )
                + "</tr>"
            )
        parts.append("</table></section>")
    return "".join(parts) + "</html>"


def run_with_resume(command, env):
    delay = 15
    while True:
        result = subprocess.run(command, env=env)
        if result.returncode == 0:
            return
        if result.returncode != 75:
            result.check_returncode()
        print(
            f"Provider unavailable; resuming saved positions in {delay}s.",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(delay)
        delay = min(180, delay * 2)


def fresh_search(root, gym, py, b, env):
    """Keep the author's native optimizer in its own checkout, including its checkpoints."""
    location = root / "search" / b
    location.mkdir(parents=True, exist_ok=True)
    helper = HERE / "fresh_search.py"
    run_with_resume([py, helper, gym, location, b], env)
    selected = list(
        (location / "gym").glob(f"tmp_react_optimizer_{b}_train_*/best_round.json")
    )
    if len(selected) != 1:
        raise ValueError(f"Expected one selected snapshot in {location}")
    return ["replay", "--from-reapo-run", str(selected[0].parent)]


def suite(args):
    root = args.output.expanduser().resolve()
    benches = list(dict.fromkeys(args.bench or BENCH))
    names = {
        b: methods(b)
        if args.action == "compare"
        else [{"evolve": OURS, "reapo-search": FRESH, "v1": V1}.get(args.action, OURS)]
        for b in benches
    }
    if args.action == "all":
        names = {b: [OURS, *methods(b), V1, FRESH] for b in benches}
    if args.method:
        if args.action != "compare":
            raise ValueError("--method selects published comparison versions")
        names = {
            b: list(
                dict.fromkeys(
                    RELEASES[3] if b == "aime_2025_agent" and v == RELEASES[4] else v
                    for v in args.method
                )
            )
            for b in benches
        }
    if args.plan:
        print(
            encoded(
                {
                    "action": args.action,
                    "benchmarks": names,
                    "epochs": 5 if args.action in ("evolve", "all") else None,
                    "test_repeats": 5,
                    "output": str(root),
                    "release": RELEASE,
                    "model": MODEL,
                }
            )
        )
        return
    if args.action == "results":
        if not (root / "cells").is_dir():
            raise ValueError(f"No experiment cells at {root}")
        report = export(root)
        print(
            f"{sum(r['status'] == 'verified' for r in report)} verified rows. Results: {root / 'results'}"
        )
        return
    gym = (
        (args.gym or Path.home() / ".cache/codefree-evolution" / RELEASE)
        .expanduser()
        .resolve()
    )
    if root == gym or gym in root.parents:
        raise ValueError("Choose a results directory outside the official checkout")
    py = (
        Path(os.path.abspath(args.python.expanduser()))
        if args.python
        else gym / ".venv/bin/python"
    )
    env = dict(os.environ, AGENTS_GYM_LLM_BACKEND="langchain", PYTHONUNBUFFERED="1")
    if args.action in ("evolve", "all") and not env.get("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY for the attribution and revision roles")
    prepare(gym, py, benches, env, args.python is not None)
    (root / "cells").mkdir(parents=True, exist_ok=True)
    for b in benches:
        for method in names[b]:
            flag = root / "requested" / b / method
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.touch()
    export(root)

    def run_bench(b):
        errors = []
        for method in names[b]:
            cell = root / "cells" / b / method
            try:
                audit = audit_path(root, b, method)
                if audit and audit.exists():
                    continue
                if method == FRESH:
                    command = fresh_search(root, gym, py, b, env)
                else:
                    if method == OURS:
                        command = ["train"]
                    elif method == V1:
                        command = ["replay"]
                    else:
                        command = ["reproduce", "--versions", method]
                run_with_resume(
                    [
                        py,
                        HERE / "run.py",
                        *command,
                        "--bench",
                        b,
                        "--gym",
                        gym,
                        "--output",
                        cell,
                        "--workers",
                        str(args.workers),
                    ],
                    env=env,
                )
                finished = audit_path(root, b, method)
                if not finished or not finished.is_file():
                    raise ValueError(f"Command exited without an audited test: {cell}")
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                errors.append(f"{b}/{method}: {exc}")
            finally:
                export(root)
        return errors

    with ThreadPoolExecutor(args.jobs) as pool:
        errors = [e for group in pool.map(run_bench, benches) for e in group]
    if errors:
        raise RuntimeError("\n".join(errors))
    print(f"Results: {root / 'results'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["compare", "evolve", "v1", "reapo-search", "results", "all"]
    )
    parser.add_argument("--output", type=Path, default=Path.home() / "codefree-results")
    parser.add_argument(
        "--bench",
        choices=list(BENCH),
        action="append",
        help="Repeat for a subset; default all three",
    )
    parser.add_argument(
        "--gym", type=Path, help="Use an existing official v1.0.0 checkout"
    )
    parser.add_argument(
        "--python",
        type=Path,
        help="Reuse an already provisioned official gym interpreter",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1, help="Simultaneous benchmarks")
    parser.add_argument(
        "--plan", action="store_true", help="Print the plan without setup or API calls"
    )
    parser.add_argument(
        "--method",
        choices=RELEASES,
        action="append",
        help="Select published comparator(s); default all",
    )
    args = parser.parse_args()
    if args.jobs < 1 or args.workers < 1:
        parser.error("jobs and workers must be positive")
    try:
        suite(args)
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
