"""Phase 3 validation runs with training seed 2027 for control and winners.

Usage: python experiments/phase3/run_validation_phase3.py [run_name ...]
With no arguments, runs the standard validation set below.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_DIR.parents[1]
TRAINER = EXPERIMENTS_DIR / "train_phase3.py"

RUNS = [
    {
        "group": "results",
        "name": "val_control_gamma099_seed2027",
        "description": "Validation seed 2027: Phase 3 control (gamma 0.99, base config)",
        "extra": [],
    },
    {
        "group": "state_enhancement",
        "name": "val_state_enhanced_seed2027",
        "description": "Validation seed 2027: extended state encoder",
        "extra": ["--encoder", "extended"],
    },
    {
        "group": "action_masking",
        "name": "val_action_masking_seed2027",
        "description": "Validation seed 2027: action masking",
        "extra": ["--action-masking"],
    },
    {
        "group": "reward_engineering",
        "name": "val_reward_death_penalty_20_seed2027",
        "description": "Validation seed 2027: death penalty 20",
        "extra": ["--reward-override", '{"death_penalty": 20}'],
    },
    {
        "group": "combined_experiments",
        "name": "val_combined_d_seed2027",
        "description": "Validation seed 2027: combined best (extended + masking + death penalty 20)",
        "extra": ["--encoder", "extended", "--action-masking", "--reward-override", '{"death_penalty": 20}'],
    },
]


def main() -> int:
    wanted = set(sys.argv[1:])
    runs = [r for r in RUNS if not wanted or r["name"] in wanted]
    procs = []
    started = time.time()
    for run in runs:
        log_path = EXPERIMENTS_DIR / run["group"] / "runs" / f"{run['name']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            str(TRAINER),
            "--group",
            run["group"],
            "--name",
            run["name"],
            "--episodes",
            "1500",
            "--seed",
            "2027",
            "--threads",
            "2",
            "--gamma",
            "0.99",
            "--eval-episodes",
            "500",
            "--description",
            run["description"],
            *run["extra"],
        ]
        log = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=log, stderr=subprocess.STDOUT)
        procs.append((run["name"], proc, log))
        print(f"started {run['name']} pid={proc.pid} log={log_path}", flush=True)
        time.sleep(0.5)
    failures = []
    for name, proc, log in procs:
        code = proc.wait()
        log.close()
        print(f"finished {name} exit={code} elapsed={time.time() - started:.1f}s", flush=True)
        if code != 0:
            failures.append(name)
    print(f"all done in {time.time() - started:.1f}s failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
