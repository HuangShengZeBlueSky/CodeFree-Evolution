"""Transport guard for the official ReAct evaluator. Never retry a low score."""

import subprocess
import sys
import time
from pathlib import Path
from gym_adapter import load
from transport import retryable


def main(args):
    from agents_gym_core.runtime.run_utils import is_endpoint_error

    label = next(x.split("=", 1)[1] for x in args if x.startswith("--experiment_name="))
    folder = Path.cwd() / "experiments" / label
    for delay in (10, 30, 60, 120, 180, 180):
        code = subprocess.call(
            [
                sys.executable,
                "-m",
                "agents_gym_core.testbed_core",
                *args,
                "--mode",
                "fill_skip_run_errors",
            ]
        )
        if code and not (folder / "final_score_per_agent.json").is_file():
            return 75 if code == 1 else code
        failed = []
        for f in folder.glob("**/run_*/results/*.json"):
            answer = load(f).get("agent_output")
            if is_endpoint_error(answer):
                if not retryable(
                    None, answer.get("title", ""), str(answer.get("details", ""))
                ):
                    return 65
                failed.append(f)
        if not failed:
            return code
        print("Retrying", len(failed), "endpoint errors", flush=True)
        time.sleep(delay)
    return 75


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
