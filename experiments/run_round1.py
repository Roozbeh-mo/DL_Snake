"""Launch all Round-1 controlled experiments in parallel and wait for them.

Each trainer is a separate process with its own run directory below
``experiments/runs/``; logs are written next to the results.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "experiments" / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

RUNS = [
    {
        "name": "control_repro",
        "overrides": {},
        "description": "Re-trained baseline config (same budget control)",
    },
    {
        "name": "exp_neurons_256",
        "overrides": {"training": {"neurons": 256}},
        "description": "Architecture capacity: 2x256 instead of 2x128",
    },
    {
        "name": "exp_gamma_099",
        "overrides": {"training": {"gamma": 0.99}},
        "description": "Discount horizon: gamma 0.99 instead of 0.95",
    },
    {
        "name": "exp_eps_decay_0997",
        "overrides": {"training": {"epsilon_decay": 0.997}},
        "description": "Exploration schedule: epsilon_decay 0.997 instead of 0.99",
    },
    {
        "name": "exp_batch_128",
        "overrides": {"training": {"batch_size": 128}},
        "description": "Gradient variance: batch 128 instead of 64",
    },
    {
        "name": "exp_repeat_penalty_050",
        "overrides": {"reward": {"repeat_penalty": 0.5}},
        "description": "Reward shaping: repeat_penalty 0.5 instead of 0.1",
    },
]


def main() -> int:
    procs = []
    started = time.time()
    for run in RUNS:
        name = run["name"]
        log_path = RUNS_DIR / f"{name}.log"
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            str(ROOT / "experiments" / "train_variant.py"),
            "--name",
            name,
            "--episodes",
            "1500",
            "--seed",
            "2026",
            "--threads",
            "2",
            "--eval-episodes",
            "500",
            "--overrides",
            json.dumps(run["overrides"]),
            "--description",
            run["description"],
        ]
        log = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        procs.append((name, proc, log))
        print(f"started {name} pid={proc.pid}", flush=True)
        time.sleep(0.5)

    failures = []
    for name, proc, log in procs:
        code = proc.wait()
        log.close()
        print(f"finished {name} exit={code}", flush=True)
        if code != 0:
            failures.append(name)
    print(f"all done in {time.time() - started:.1f}s failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
