"""Run the published DSPy solver and scorer in a private copy of the official gym."""

import copy
import contextlib
import fcntl
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


from study import BENCH, MODEL
from transport import ProviderOutage, retryable


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def bind(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f"Resume configuration changed: {path}")
    else:
        save(path, value)


class Gym:
    def __init__(self, source, out, bench, workers):
        self.out, self.bench, self.workers = out, bench, workers
        self.tree = out / "gym"
        if not self.tree.exists():
            # Atomically publish a complete tree even if initialization is interrupted.
            if source == out or source in out.parents:
                raise ValueError(
                    "Put the experiment output outside the source gym checkout"
                )
            gepa = (source / "gepa-artifact").resolve()
            if not (gepa / "gepa_artifact").is_dir():
                raise ValueError(
                    "Initialize the official gepa-artifact submodule first"
                )
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                staging = Path(tmp) / "gym"
                staging.mkdir()
                shutil.copytree(
                    source / "src",
                    staging / "src",
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
                shutil.copy2(source / "pyproject.toml", staging)
                (staging / "gepa-artifact").symlink_to(gepa, target_is_directory=True)
                staging.rename(self.tree)
        self.agent = self.tree / "src/agents_gym_core/agents" / bench
        self.registry = self.agent / "versions.yaml"
        self.env = dict(
            os.environ,
            PYTHONPATH=str(self.tree / "src")
            + os.pathsep
            + os.environ.get("PYTHONPATH", ""),
            AGENTS_GYM_LLM_BACKEND="langchain",
            UIPATH_AGENTS_GYM_TEMPERATURE="1.0",
            UIPATH_AGENTS_GYM_LOOP_RECURSION_LIMIT="20",
        )

    def dataset(self, split):
        stem = self.bench if self.bench != "aime_2025_agent" else "aime"
        suffix = (
            "2025" if self.bench == "aime_2025_agent" and split == "test" else split
        )
        return f"evaluations/eval-sets/evaluation-set-{stem}_{suffix}.json"

    def rows(self, split):
        entries = load(self.agent / self.dataset(split))["evaluations"]
        rows = {r["name"]: r for r in entries}
        expected = BENCH[self.bench][("train", "val", "test").index(split)]
        if len(rows) != len(entries) or len(rows) != expected:
            raise ValueError(f"Unexpected {self.bench} {split} split size")
        return rows

    def baseline(self):
        import yaml

        a = yaml.safe_load(self.registry.read_text())["baseline-test"]["agent"]
        refs = a.get("signature_prompts") or {"solve": a["system_prompt"]}
        return {
            k: (self.agent / v.removeprefix("core::")).read_text().strip()
            for k, v in refs.items()
        }

    def register(self, ident, prompts, split, extra_prompts=None):
        import yaml

        versions = yaml.safe_load(self.registry.read_text())
        if set(prompts) != set(self.baseline()):
            raise ValueError(
                "Candidate fields must match the original predictor instructions"
            )
        name = f"cf-{ident}-{split}"
        version = copy.deepcopy(versions["baseline-test"])
        version["version"] = name
        agent = version["agent"]
        agent["evaluation_sets"] = ["core::" + self.dataset(split)]
        for key, text in prompts.items():
            rel = Path("prompts/codefree") / ident / (key + ".md")
            file = self.agent / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            if file.exists() and file.read_text() != text:
                raise ValueError(
                    f"Candidate ID reused with different contents: {ident}"
                )
            file.write_text(text)
            if "signature_prompts" in agent:
                agent["signature_prompts"][key] = "core::" + str(rel)
            else:
                agent["system_prompt"] = "core::" + str(rel)
        for field, text in (extra_prompts or {}).items():
            if field not in ("system_prompt", "user_prompt"):
                raise ValueError("Unknown prompt slot")
            rel = Path("prompts/codefree") / ident / (field + ".md")
            (self.agent / rel).write_text(text)
            agent[field] = "core::" + str(rel)
        if versions.get(name) != version:
            versions[name] = version
            tmp = self.registry.with_suffix(".tmp")
            tmp.write_text(yaml.safe_dump(versions, sort_keys=False))
            tmp.replace(self.registry)
        return name

    def evaluate(self, label, version, names, repeats=1):
        names = list(names)
        folder = self.out / "evals" / label
        bind(
            self.out / "requests" / (label + ".json"),
            dict(version=version, names=names, repeats=repeats, model=MODEL),
        )
        if (folder / "final_score_per_agent.json").is_file():
            try:
                return self.audit(folder, version, names, repeats)
            except (RuntimeError, FileNotFoundError):
                pass  # The official fill mode retries incomplete or unavailable positions.
        args = [
            sys.executable,
            "-m",
            "agents_gym_core.testbed_core",
            "--agents",
            self.bench + ":" + version,
            "--models",
            MODEL,
            "--num_runs",
            str(repeats),
            "--aggregation_mode",
            "datapoint_run",
            "--mode",
            "fill_skip_run_errors",
            "--max_concurrency",
            str(self.workers),
            "--experiment_name",
            label,
            "--output_dir",
            str(folder.parent),
            "--datapoints",
            *names,
        ]
        log = self.out / "logs" / (label + ".log")
        log.parent.mkdir(exist_ok=True)
        with contextlib.ExitStack() as stack:
            shared = os.getenv("CODEFREE_RETRIEVAL_LOCK")
            if self.bench != "aime_2025_agent" and shared:
                lock = stack.enter_context(Path(shared).open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX)
            with log.open("a") as f:
                start = f.tell()
                process = subprocess.run(
                    args,
                    cwd=self.tree,
                    env=self.env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if process.returncode:
                with log.open("rb") as f:
                    f.seek(max(start, log.stat().st_size - 16000))
                    last = f.read().decode(errors="replace")
                if retryable(None, details=last):
                    raise ProviderOutage(f"Provider outage during {label}. See {log}")
                raise subprocess.CalledProcessError(process.returncode, args)
        return self.audit(folder, version, names, repeats)

    def audit(self, folder, version, names, repeats):
        from agents_gym_core.runtime.run_utils import (
            EVALUATOR_EXCEPTION_PREFIX,
            is_endpoint_error,
        )

        found = {}
        for p in folder.glob("**/run_*/results/*.json"):
            r = load(p)
            key = r["datapoint_name"], int(p.parents[1].name[4:])
            if key in found or r["score"] not in (0, 1):
                raise ValueError(f"Invalid or duplicate score in {p}")
            output = r.get("agent_output")
            if is_endpoint_error(output):
                if retryable(
                    None, output.get("title", ""), str(output.get("details", ""))
                ):
                    raise ProviderOutage(
                        f"Provider outage in {p}; resume to fill this position"
                    )
                raise RuntimeError(f"Endpoint configuration error in {p}")
            if str(r.get("details", "")).startswith(EVALUATOR_EXCEPTION_PREFIX):
                raise RuntimeError(f"Evaluator exception in {p}")
            found[key] = (int(r["score"]), p)
        expected = {(n, i) for n in names for i in range(1, repeats + 1)}
        if set(found) != expected:
            raise RuntimeError(
                f"Coverage mismatch in {folder.name}: {len(found)}/{len(expected)}"
            )
        per = [sum(found[n, i][0] for n in names) for i in range(1, repeats + 1)]
        official = load(folder / "final_score_per_agent.json")
        summary = next(iter(official.values()))[self.bench + "__" + version]["all_data"]
        if not math.isclose(
            summary["runs_mean"], sum(per) / len(found), abs_tol=0.0001
        ):
            raise ValueError("Official mean disagrees with per-case records")
        for i, correct in enumerate(per, 1):
            if not math.isclose(
                summary["runs"][f"run_{i}"], correct / len(names), abs_tol=0.0001
            ):
                raise ValueError(f"Official run {i} disagrees with per-case records")
        save(
            folder / "audited.json",
            dict(version=version, n=len(names), repeats=repeats, correct=per),
        )
        return found


def evidence(row, scored):
    score, path = scored
    r = load(path)
    return dict(
        inputs=row["inputs"],
        expected=next(iter(row["evaluationCriterias"].values()))["expectedOutput"],
        actual=r.get("agent_output"),
        score=score,
    )


def trace_text(path):
    file = path.parents[1] / "output.json"
    if not file.is_file():
        return "No model spans were recorded."
    segments = []
    for trace in load(file):
        for resource in trace.get("resource_spans", []):
            for scope in resource.get("scope_spans", []):
                for span in scope.get("spans", []):
                    attrs = {
                        x["key"]: x.get("value", {}).get("string_value", "")
                        for x in span.get("attributes", [])
                    }
                    if (
                        attrs.get("openinference.span.kind") == "LLM"
                        or "llm.model_name" in attrs
                    ):
                        segments.append(
                            {
                                "call": span.get("name"),
                                "input": attrs.get("input.value"),
                                "output": attrs.get("output.value"),
                            }
                        )
    return json.dumps(segments, ensure_ascii=False)
