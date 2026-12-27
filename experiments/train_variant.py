"""Phase 2 controlled training experiments.

Each run starts from a fresh network with the same architecture/seed/episode
budget as the control run and changes exactly one configuration variable (via
``--overrides``).  Everything is written below the run directory; project
``data/`` and ``models/`` are never modified.

Example:
    python experiments/train_variant.py --name exp_gamma_099 \
        --episodes 1500 --seed 2026 --threads 2 \
        --overrides '{"training": {"gamma": 0.99}}' \
        --description "Higher discount horizon"
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_DIR.parent
for entry in (str(PROJECT_ROOT), str(EXPERIMENTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch  # noqa: E402

from config import Settings  # noqa: E402
from storage.checkpoint_manager import CheckpointManager, CheckpointError  # noqa: E402
from storage.statistics_store import StatisticsStore  # noqa: E402


def _deep_update(base: Dict[str, Any], overrides: Dict[str, Any], name: str) -> None:
    for key, value in overrides.items():
        if key not in base:
            raise KeyError(f"Unknown settings key {name}.{key}")
        if isinstance(value, dict):
            if not isinstance(base[key], dict):
                raise ValueError(f"Override {name}.{key} must be a scalar")
            _deep_update(base[key], value, f"{name}.{key}")
        else:
            base[key] = value


def build_variant_settings(overrides: Dict[str, Any], episodes: int) -> Settings:
    base_path = PROJECT_ROOT / "data" / "settings.json"
    if base_path.exists():
        raw = json.loads(base_path.read_text(encoding="utf-8"))
        settings = Settings.from_dict(raw)
    else:
        settings = Settings()
    merged = settings.to_dict()
    _deep_update(merged, overrides, "settings")
    variant = Settings.from_dict(merged)
    variant.training.episodes = int(episodes)
    variant.validate()
    return variant


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train a single-variable experiment.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--overrides", default="{}", help="JSON object, e.g. {\"training\": {\"gamma\": 0.99}}")
    parser.add_argument("--description", default="")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--eval-seed-start", type=int, default=100000)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, args.threads)))
    os.environ.setdefault("MKL_NUM_THREADS", str(max(1, args.threads)))
    torch.set_num_threads(max(1, args.threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    overrides = json.loads(args.overrides) if args.overrides.strip() else {}
    if not isinstance(overrides, dict):
        raise ValueError("--overrides must be a JSON object")
    variant_settings = build_variant_settings(overrides, args.episodes)

    out_dir = Path(args.out_dir) if args.out_dir else (EXPERIMENTS_DIR / "runs" / args.name)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    if (out_dir / "summary.json").exists() and not args.force:
        print(f"Refusing to overwrite existing run at {out_dir} (use --force)")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data"
    models_dir = out_dir / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "name": args.name,
        "description": args.description,
        "overrides": overrides,
        "episodes": args.episodes,
        "seed": args.seed,
        "threads": args.threads,
        "base_settings_file": "data/settings.json",
        "variant_settings": variant_settings.to_dict(),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    progress_path = out_dir / "progress.jsonl"
    progress_path.write_text("", encoding="utf-8")
    last_logged = {"episode": -1}

    def on_progress(progress: Dict[str, Any]) -> None:
        completed = int(progress.get("episodes_completed", 0))
        target = int(progress.get("episodes_target", 0))
        if completed == last_logged["episode"]:
            return
        # Log every 25 episodes plus the final episode.
        if completed % 25 != 0 and completed != target:
            return
        last_logged["episode"] = completed
        line = {
            "episode": completed,
            "target": target,
            "run_avg_score": round(float(progress.get("run_avg_score", 0.0)), 4),
            "best_score": int(progress.get("best_score", 0)),
            "epsilon": round(float(progress.get("epsilon", 0.0)), 6),
            "run_steps": int(progress.get("run_steps", 0)),
            "speed_steps_per_sec": round(float(progress.get("speed_steps_per_sec", 0.0)), 1),
            "updates": int(progress.get("updates", 0)),
            "buffer_size": int(progress.get("buffer_size", 0)),
            "duration_s": round(float(progress.get("duration_s", 0.0)), 2),
            "status": progress.get("status"),
        }
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    # Imports after thread setup.
    from ai.trainer import create_fresh_session  # noqa: E402

    started = time.perf_counter()
    print(f"[{args.name}] training for {args.episodes} episodes seed={args.seed} overrides={overrides}", flush=True)
    store = StatisticsStore(data_dir)
    checkpoints = CheckpointManager(models_dir)
    try:
        session = create_fresh_session(
            settings=variant_settings,
            store=store,
            checkpoints=checkpoints,
            device="cpu",
            seed=args.seed,
            progress_callback=on_progress,
        )
        summary = session.run()
    except CheckpointError as exc:
        print(f"[{args.name}] training failed: {exc}", flush=True)
        return 1
    train_seconds = time.perf_counter() - started

    out: Dict[str, Any] = {
        "name": args.name,
        "description": args.description,
        "overrides": overrides,
        "episodes": args.episodes,
        "seed": args.seed,
        "train_seconds": round(train_seconds, 2),
        "training_summary": dataclasses.asdict(summary),
        "variant_settings": variant_settings.to_dict(),
        "model_path": str((out_dir / "models" / "dqn_model.pt").resolve()),
    }
    (out_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[{args.name}] training done in {train_seconds:.1f}s: completed={summary.episodes_completed} "
        f"mean(eps-greedy)={summary.mean_score:.2f} best={summary.best_score} eps={summary.final_epsilon:.4f} "
        f"steps={summary.steps} model_exported={summary.model_exported}",
        flush=True,
    )

    if not args.skip_eval:
        from evaluate import evaluate_model  # noqa: E402

        eval_summary = evaluate_model(
            model_path=out_dir / "models" / "dqn_model.pt",
            label=args.name,
            episodes=args.eval_episodes,
            seed_start=args.eval_seed_start,
            settings_path=PROJECT_ROOT / "data" / "settings.json",
            threads=args.threads,
        )
        (out_dir / "eval.json").write_text(json.dumps(eval_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        score = eval_summary["score"]
        print(
            f"[{args.name}] greedy eval ({args.eval_episodes} seeds): mean={score['mean']:.2f} "
            f"median={score['median']:.2f} std={score['std']:.2f} min={score['min']} max={score['max']} "
            f"causes={eval_summary['death_causes']['broad']}",
            flush=True,
        )
    print(f"[{args.name}] artifacts: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
