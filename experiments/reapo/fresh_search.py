"""Start or resume the vendor search, isolated from the released versions."""

import fcntl
from pathlib import Path
import shutil
import subprocess
import sys

from gym_adapter import Gym, save, bind
from study import MODEL
from transport import ProviderOutage, retryable


def search(source, output, bench, optimizer=MODEL, workers=None):
    with (output / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        gym = Gym(source, output, bench, 4)
        if workers is not None:
            bind(
                output / "settings.json",
                dict(optimizer=optimizer, solver=MODEL, workers=workers, rounds=5),
            )
            # Only the private checkout is touched. Keep the upstream optimizer and its tools.
            rel = "src/agents_gym_core/prompt_optimization/mcp_tools/tools_runner.py"
            original = (source / rel).read_text()
            expected = 'cmd = [sys.executable, "-m", "agents_gym_core.testbed_core"]'
            if (
                original.count(expected) != 1
                or original.count("--max_concurrency=50") != 1
            ):
                raise ValueError("Unexpected official launch interface")
            wrapper = str(Path(__file__).with_name("vendor_eval.py").resolve())
            updated = original.replace(
                expected, "cmd = [sys.executable, " + repr(wrapper) + "]"
            ).replace("--max_concurrency=50", f"--max_concurrency={workers}")
            (gym.tree / rel).write_text(updated)
        scripts = gym.tree / "scripts"
        if not scripts.exists():
            shutil.copytree(source / "scripts", scripts)
        pattern = f"tmp_react_optimizer_{bench}_train_*"
        marker = output / "search-finished.json"
        if (
            marker.is_file()
            and len(list(gym.tree.glob(pattern + "/best_round.json"))) == 1
        ):
            return
        env = dict(
            gym.env,
            PY=sys.executable,
            OPTIMIZER_MODEL=optimizer,
            LOOP_MODEL=MODEL,
            SKILL="full",
            ABLATION="full",
            ROUNDS="5",
            CONTINUE="1" if any(gym.tree.glob(pattern)) else "0",
        )
        cmd = ["bash", scripts / "run_react_benchmarks.sh", bench]
        result = subprocess.run(cmd, env=env, cwd=gym.tree)
        if result.returncode:
            logs = list(
                (gym.tree / "experiments/run_logs").glob(
                    "react_" + bench + "_opt_*.log"
                )
            )
            if logs:
                f = max(logs, key=lambda p: p.stat().st_mtime)
                with f.open("rb") as log:
                    log.seek(max(0, f.stat().st_size - 16000))
                    tail = log.read().decode(errors="replace")
                if retryable(None, details=tail):
                    raise ProviderOutage(f"Provider outage; see {f}")
            result.check_returncode()
        selected = list(gym.tree.glob(pattern + "/best_round.json"))
        if len(selected) != 1:
            raise ValueError("Search exited without a unique selected round")
        save(
            marker,
            {
                "selected": str(selected[0].relative_to(output)),
                "scored_rounds": len(
                    list(selected[0].parent.glob("round_*/round_stats.json"))
                ),
            },
        )


if __name__ == "__main__":
    try:
        search(
            Path(sys.argv[1]),
            Path(sys.argv[2]),
            sys.argv[3],
            *([sys.argv[4], int(sys.argv[5])] if len(sys.argv) > 4 else []),
        )
    except ProviderOutage as exc:
        print(exc, file=sys.stderr)
        sys.exit(75)
