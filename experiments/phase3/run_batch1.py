"""Run all Phase 3 Round-1 experiments (seed 2026, gamma 0.99, 1500 episodes).

Each experiment runs in its own process (2 CPU threads) and writes to
``experiments/phase3/<group>/runs/<name>/``.  Logs are stored next to the run.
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
        "name": "control_gamma099",
        "description": "Round 1 control: gamma 0.99, legacy encoder, no masking, base reward",
        "extra": [],
    },
    {
        "group": "state_enhancement",
        "name": "state_enhanced",
        "description": "Experiment A: extended 27-feature state encoder",
        "extra": ["--encoder", "extended"],
    },
    {
        "group": "action_masking",
        "name": "action_masking",
        "description": "Experiment B: action masking over immediately fatal moves",
        "extra": ["--action-masking"],
    },
    {
        "group": "reward_engineering",
        "name": "reward_death_penalty_20",
        "description": "Experiment C1: death penalty 20 (base 10)",
        "extra": ["--reward-override", '{"death_penalty": 20}'],
    },
    {
        "group": "reward_engineering",
        "name": "reward_trap_penalty_050",
        "description": "Experiment C2: one-time penalty 0.5 when entering a space<length pocket",
        "extra": ["--trap-penalty", "0.5"],
    },
]


def main() -> int:
    procs = []
    started = time.time()
    for run in RUNS:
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
            "2026",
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
