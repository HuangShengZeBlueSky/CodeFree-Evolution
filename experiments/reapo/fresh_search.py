"""Start or resume the vendor search, isolated from the released versions."""

import fcntl
from pathlib import Path
import shutil
import subprocess
import sys

from gym_adapter import Gym, save
from study import MODEL


def search(source, output, bench):
    with (output / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gym = Gym(source, output, bench, 4)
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
            OPTIMIZER_MODEL=MODEL,
            LOOP_MODEL=MODEL,
            SKILL="full",
            ABLATION="full",
            ROUNDS="5",
            CONTINUE="1" if any(gym.tree.glob(pattern)) else "0",
        )
        subprocess.run(
            ["bash", scripts / "run_react_benchmarks.sh", bench],
            env=env,
            cwd=gym.tree,
            check=True,
        )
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
    search(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
