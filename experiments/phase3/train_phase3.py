"""Phase 3 controlled training runner.

Base for all Phase 3 experiments is the Phase 2 winning configuration
(gamma=0.99, 1500 episodes) with a fresh network.  Each experiment changes one
main variable (encoder, action masking, or reward term) and stores all outputs
in its own directory under ``experiments/phase3/<group>/runs/<name>/``.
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
PROJECT_ROOT = EXPERIMENTS_DIR.parents[1]
for entry in (str(PROJECT_ROOT), str(EXPERIMENTS_DIR), str(EXPERIMENTS_DIR / "reward_engineering")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch  # noqa: E402

from ai.agent import DQNAgent  # noqa: E402
from ai.state_encoder import ExtendedStateEncoder, StateEncoder  # noqa: E402
from ai.trainer import TrainingSession  # noqa: E402
from config import RewardConfig, Settings  # noqa: E402
from game.environment import SnakeEnvironment  # noqa: E402
from game.snake import ACTION_COUNT  # noqa: E402
from storage.checkpoint_manager import CheckpointManager  # noqa: E402
from storage.statistics_store import StatisticsStore  # noqa: E402

PHASE3_MODELS_DIR = EXPERIMENTS_DIR / "models"


def _build_settings(args) -> Settings:
    raw = json.loads((PROJECT_ROOT / "data" / "settings.json").read_text(encoding="utf-8"))
    settings = Settings.from_dict(raw)
    settings.training.gamma = float(args.gamma)
    settings.training.episodes = int(args.episodes)
    if args.reward_override:
        overrides = json.loads(args.reward_override)
        if not isinstance(overrides, dict):
            raise ValueError("--reward-override must be a JSON object")
        base = settings.reward.to_dict()
        for key, value in overrides.items():
            if key not in base:
                raise KeyError(f"Unknown reward field: {key}")
            base[key] = value
        settings.reward = RewardConfig.from_dict(base)
    settings.validate()
    return settings


def _attach_metadata(path: Path, metadata: Dict[str, Any]) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected payload in {path}")
    payload.update(metadata)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train a Phase 3 experiment.")
    parser.add_argument("--group", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--encoder", choices=("legacy", "extended"), default="legacy")
    parser.add_argument("--action-masking", action="store_true")
    parser.add_argument("--reward-override", default="{}")
    parser.add_argument("--trap-penalty", type=float, default=0.0)
    parser.add_argument("--description", default="")
    parser.add_argument("--eval-episodes", type=int, default=500)
    parser.add_argument("--eval-seed-start", type=int, default=100000)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, args.threads)))
    os.environ.setdefault("MKL_NUM_THREADS", str(max(1, args.threads)))
    torch.set_num_threads(max(1, args.threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    settings = _build_settings(args)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else EXPERIMENTS_DIR / args.group / "runs" / args.name
    )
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

    encoder = ExtendedStateEncoder() if args.encoder == "extended" else StateEncoder()
    env_kwargs = dict(
        reward_config=settings.reward,
        max_steps_without_food=settings.training.max_steps_without_food,
        seed=args.seed,
        encoder=encoder,
    )
    if args.trap_penalty > 0:
        from custom_env import TrapPenaltyEnvironment  # noqa: E402

        env = TrapPenaltyEnvironment(trap_penalty=args.trap_penalty, **env_kwargs)
    else:
        env = SnakeEnvironment(**env_kwargs)

    agent = DQNAgent(
        env.state_dim,
        ACTION_COUNT,
        settings.training,
        device="cpu",
        seed=args.seed,
        action_masking=args.action_masking,
    )
    store = StatisticsStore(data_dir)
    checkpoints = CheckpointManager(models_dir)
    run_id = store.begin_training_run(settings.training, settings.reward)

    config = {
        "name": args.name,
        "group": args.group,
        "description": args.description,
        "episodes": args.episodes,
        "seed": args.seed,
        "threads": args.threads,
        "gamma": args.gamma,
        "encoder": args.encoder,
        "action_masking": bool(args.action_masking),
        "reward_override": json.loads(args.reward_override) if args.reward_override else {},
        "trap_penalty": args.trap_penalty,
        "variant_settings": settings.to_dict(),
        "architecture": agent.architecture,
        "num_parameters": agent.num_parameters,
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
            "duration_s": round(float(progress.get("duration_s", 0.0)), 2),
            "status": progress.get("status"),
        }
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    metadata = {
        "name": args.name,
        "group": args.group,
        "encoder": args.encoder,
        "action_masking": bool(args.action_masking),
        "trap_penalty": float(args.trap_penalty),
        "reward_override": config["reward_override"],
    }

    started = time.perf_counter()
    print(
        f"[{args.name}] group={args.group} episodes={args.episodes} seed={args.seed} "
        f"gamma={args.gamma} encoder={args.encoder} masking={args.action_masking} "
        f"trap={args.trap_penalty} reward_override={config['reward_override']}",
        flush=True,
    )
    try:
        session = TrainingSession(
            agent=agent,
            env=env,
            store=store,
            checkpoints=checkpoints,
            settings=settings,
            run_id=run_id,
            progress_callback=on_progress,
        )
        summary = session.run()
    except Exception as exc:
        print(f"[{args.name}] training failed: {type(exc).__name__}: {exc}", flush=True)
        raise
    train_seconds = time.perf_counter() - started

    out: Dict[str, Any] = {
        "name": args.name,
        "group": args.group,
        "description": args.description,
        "config": config,
        "train_seconds": round(train_seconds, 2),
        "training_summary": dataclasses.asdict(summary),
        "model_path": str((models_dir / "dqn_model.pt").resolve()),
    }
    (out_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[{args.name}] training done in {train_seconds:.1f}s: completed={summary.episodes_completed} "
        f"mean(eps-greedy)={summary.mean_score:.2f} best={summary.best_score} "
        f"eps={summary.final_epsilon:.4f} steps={summary.steps} model_exported={summary.model_exported}",
        flush=True,
    )

    # Attach encoder/masking metadata to the exported model and checkpoint, and
    # keep an immutable copy under experiments/phase3/models/.
    model_path = models_dir / "dqn_model.pt"
    checkpoint_path = models_dir / "checkpoints" / "dqn_checkpoint.pt"
    _attach_metadata(model_path, metadata)
    if checkpoint_path.exists():
        _attach_metadata(checkpoint_path, metadata)
    PHASE3_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    import shutil

    shutil.copy2(model_path, PHASE3_MODELS_DIR / f"{args.name}.pt")
    if checkpoint_path.exists():
        shutil.copy2(checkpoint_path, PHASE3_MODELS_DIR / f"{args.name}_checkpoint.pt")

    if not args.skip_eval:
        from phase3_evaluate import evaluate_model  # noqa: E402

        eval_summary = evaluate_model(
            model_path=model_path,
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
            f"causes={eval_summary['death_causes']['broad']} "
            f"fatal_reckless={eval_summary['decision_quality']['fatal_reckless']}",
            flush=True,
        )
    print(f"[{args.name}] artifacts: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
