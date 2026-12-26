"""Second training-seed validation for the control config and the best candidate."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "experiments" / "runs"

RUNS = [
    {
        "name": "val_control_seed2027",
        "seed": 2027,
        "overrides": {},
        "description": "Validation seed 2027: baseline config control",
    },
    {
        "name": "val_gamma_099_seed2027",
        "seed": 2027,
        "overrides": {"training": {"gamma": 0.99}},
        "description": "Validation seed 2027: gamma 0.99",
    },
]


def main() -> int:
    procs = []
    started = time.time()
    for run in RUNS:
        log_path = RUNS_DIR / f"{run['name']}.log"
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            str(ROOT / "experiments" / "train_variant.py"),
            "--name",
            run["name"],
            "--episodes",
            "1500",
            "--seed",
            str(run["seed"]),
            "--threads",
            "4",
            "--eval-episodes",
            "500",
            "--overrides",
            json.dumps(run["overrides"]),
            "--description",
            run["description"],
        ]
        log = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
        procs.append((run["name"], proc, log))
        print(f"started {run['name']} pid={proc.pid}", flush=True)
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
