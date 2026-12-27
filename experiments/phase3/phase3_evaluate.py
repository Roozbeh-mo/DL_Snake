"""Phase 3 evaluation harness.

Supports legacy 18-feature encoders, the extended 27-feature encoder and
optional action masking stored in a model's metadata.  Evaluation uses the
same greedy policy (epsilon=0), fixed seeds and project settings as Phase 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
for entry in (str(PROJECT_ROOT), str(EXPERIMENTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch  # noqa: E402

from ai.action_mask import (  # noqa: E402
    legal_action_mask_from_observation,
    select_masked_action,
)
from ai.agent import DQNAgent  # noqa: E402
from ai.state_encoder import (  # noqa: E402
    EXTENDED_STATE_DIM,
    ExtendedStateEncoder,
    StateEncoder,
)
from config import Settings  # noqa: E402
from game.environment import SnakeEnvironment  # noqa: E402
from game.snake import VECTORS, Action, Direction, rotate_direction  # noqa: E402

ACTION_NAMES = ("STRAIGHT", "RIGHT", "LEFT")


def _manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def encoder_from_name(name: str):
    if name == "extended":
        return ExtendedStateEncoder()
    if name == "legacy":
        return StateEncoder()
    raise ValueError(f"Unknown encoder name: {name}")


def load_phase3_policy(model_path: Path, settings: Settings, device: str = "cpu"):
    """Load a policy and the matching encoder from payload metadata."""
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{model_path} is not a valid payload")
    arch = payload.get("architecture")
    if not isinstance(arch, dict):
        raise ValueError(f"{model_path} has no architecture metadata")
    encoder_name = payload.get("encoder", "extended" if arch.get("state_dim") == EXTENDED_STATE_DIM else "legacy")
    encoder = encoder_from_name(str(encoder_name))
    if encoder.state_dim != arch.get("state_dim"):
        raise ValueError(
            f"Encoder {encoder_name} produces {encoder.state_dim} features, "
            f"but model expects {arch.get('state_dim')}"
        )
    if "state_dict" in payload:
        agent = DQNAgent.from_model_payload(payload, settings.training, device=device)
    elif "policy_state_dict" in payload:
        agent = DQNAgent.from_checkpoint(payload, settings.training, device=device)
    else:
        raise ValueError(f"Unknown model payload in {model_path}")
    agent.epsilon = 0.0
    return agent, encoder, payload


def _new_env(settings: Settings, encoder, seed: int) -> SnakeEnvironment:
    return SnakeEnvironment(
        reward_config=settings.reward,
        max_steps_without_food=settings.training.max_steps_without_food,
        seed=seed,
        encoder=encoder,
    )


def evaluate_agent(
    agent: DQNAgent,
    encoder,
    settings: Settings,
    *,
    episodes: int = 500,
    seed_start: int = 100000,
) -> Dict[str, Any]:
    """Evaluate an already-built agent with pure greedy action selection."""
    records: List[Dict[str, Any]] = []
    for seed in range(seed_start, seed_start + episodes):
        env = _new_env(settings, encoder, seed)
        obs = env.reset()
        game = env.game
        rc = env.reward_config
        components = {
            "food_reward": 0.0,
            "win_reward": 0.0,
            "death_penalty": 0.0,
            "step_penalty": 0.0,
            "distance_reward_positive": 0.0,
            "distance_reward_negative": 0.0,
            "repeat_penalty": 0.0,
            "truncation_penalty": 0.0,
        }
        total_reward = 0.0
        action_counts: Counter = Counter()
        state_visits: Counter = Counter()
        cell_visits: Counter = Counter()
        revisited_steps = 0
        reckless_steps = 0
        forced_danger_steps = 0
        masked_forced_steps = 0
        max_no_food_gap = 0
        trapped_steps = 0
        q_gaps: List[float] = []
        fatal_action_danger: Optional[bool] = None
        fatal_safe_alternative: Optional[bool] = None
        final_space_before_death: Optional[int] = None
        end = "unknown"
        death_detail = ""
        while True:
            obs_before = np.asarray(obs, dtype=np.float32)
            head = tuple(game.snake.head)
            direction = int(game.snake.direction)
            state_visits[(head[0], head[1], direction)] += 1
            q_values = agent.q_values(obs_before)
            danger = obs_before[:3] >= 0.5
            legal = ~danger
            if agent.action_masking:
                action, _ = select_masked_action(q_values, legal)
                if not bool(np.any(legal)):
                    masked_forced_steps += 1
            else:
                action = int(np.argmax(q_values))
            action_counts[ACTION_NAMES[action]] += 1
            if len(q_values) >= 2:
                sorted_q = np.sort(q_values)
                q_gaps.append(float(sorted_q[-1] - sorted_q[-2]))
            chosen_danger = bool(danger[action])
            safe_alternative = any(bool(legal[i]) for i in range(3) if i != action)
            if chosen_danger:
                if safe_alternative:
                    reckless_steps += 1
                else:
                    forced_danger_steps += 1

            previous_food = game.food
            previous_distance = _manhattan(head, previous_food) if previous_food is not None else 0
            intended = rotate_direction(Direction(direction), Action(action))
            vx, vy = VECTORS[int(intended)]
            attempted_head = (head[0] + vx, head[1] + vy)
            pre_space = round(float(obs_before[16]) * game.width * game.height)
            pre_length = round(float(obs_before[17]) * game.width * game.height)
            output = env.step(action)
            info = output.info
            total_reward += float(output.reward)
            if info.get("ate_food"):
                components["food_reward"] += rc.food_reward
                if info.get("won"):
                    components["win_reward"] += rc.win_reward
            elif info.get("collision") not in (None, "none"):
                components["death_penalty"] -= rc.death_penalty
            else:
                components["step_penalty"] -= rc.step_penalty
                if previous_food is not None:
                    new_distance = _manhattan(tuple(game.snake.head), previous_food)
                    shaped = rc.distance_reward * (previous_distance - new_distance)
                    if shaped >= 0:
                        components["distance_reward_positive"] += shaped
                    else:
                        components["distance_reward_negative"] += shaped
                if info.get("revisited"):
                    components["repeat_penalty"] -= rc.repeat_penalty
                    revisited_steps += 1
            if output.truncated:
                components["truncation_penalty"] -= rc.truncation_penalty
            cell_visits[tuple(game.snake.head)] += 1
            max_no_food_gap = max(max_no_food_gap, int(game.steps_since_food))
            space_now = round(float(output.observation[16]) * game.width * game.height)
            length_now = round(float(output.observation[17]) * game.width * game.height)
            if space_now < length_now:
                trapped_steps += 1
            done = bool(output.terminated or output.truncated)
            obs = output.observation
            if done:
                final_space_before_death = pre_space
                if info.get("won"):
                    end = "win"
                    death_detail = "board_filled"
                elif output.truncated:
                    end = "timeout_no_food"
                    death_detail = f"gap_{max_no_food_gap}"
                elif info.get("collision") == "wall":
                    if attempted_head[0] < 0:
                        side = "left"
                    elif attempted_head[0] >= game.width:
                        side = "right"
                    elif attempted_head[1] < 0:
                        side = "top"
                    else:
                        side = "bottom"
                    end = f"wall_{side}"
                    death_detail = "straight" if action == int(Action.STRAIGHT) else "turn"
                elif info.get("collision") == "body":
                    body = list(game.snake.body)
                    index = body.index(attempted_head) if attempted_head in body else -1
                    length = len(body)
                    if index >= 0 and index <= 2:
                        zone = "near_head"
                    elif index >= 0 and index >= length - 2:
                        zone = "tail_area"
                    else:
                        zone = "mid_body"
                    end = f"self_body_{zone}"
                    death_detail = f"body_index={index}/{length}"
                else:
                    end = "collision_other"
                    death_detail = str(info.get("collision"))
                if info.get("collision") not in (None, "none"):
                    fatal_action_danger = chosen_danger
                    fatal_safe_alternative = bool(safe_alternative) if chosen_danger else None
                break
        steps = max(1, int(game.steps))
        records.append(
            {
                "seed": seed,
                "score": int(game.score),
                "steps": int(game.steps),
                "end": end,
                "death_detail": death_detail,
                "reward": round(total_reward, 4),
                "reward_components": {k: round(v, 4) for k, v in components.items()},
                "revisited_steps": int(revisited_steps),
                "revisited_ratio": round(revisited_steps / steps, 4),
                "max_cell_visits": int(max(cell_visits.values())) if cell_visits else 0,
                "max_state_visits": int(max(state_visits.values())) if state_visits else 0,
                "max_no_food_gap": int(max_no_food_gap),
                "trapped_steps": int(trapped_steps),
                "min_free_margin": int(space_now - length_now) if done else 0,
                "final_space_before_death": final_space_before_death,
                "reckless_steps": int(reckless_steps),
                "forced_danger_steps": int(forced_danger_steps),
                "masked_forced_steps": int(masked_forced_steps),
                "fatal_action_danger": fatal_action_danger,
                "fatal_safe_alternative": fatal_safe_alternative,
                "action_counts": {k: int(v) for k, v in action_counts.items()},
                "average_q_gap": round(float(np.mean(q_gaps)), 5) if q_gaps else 0.0,
            }
        )

    scores = np.asarray([r["score"] for r in records], dtype=np.float64)
    steps_arr = np.asarray([r["steps"] for r in records], dtype=np.float64)
    rewards = np.asarray([r["reward"] for r in records], dtype=np.float64)
    causes = Counter(r["end"] for r in records)
    broad = Counter()
    for cause, count in causes.items():
        if cause == "win":
            broad["win"] += count
        elif cause == "timeout_no_food":
            broad["timeout_no_food"] += count
        elif cause.startswith("wall_"):
            broad["wall"] += count
        elif cause.startswith("self_body_"):
            broad["self_collision"] += count
        else:
            broad["other"] += count
    reckless = sum(r["reckless_steps"] for r in records)
    forced = sum(r["forced_danger_steps"] for r in records)
    danger_total = reckless + forced
    fatal_reckless = sum(1 for r in records if r["fatal_action_danger"] and r["fatal_safe_alternative"])
    fatal_forced = sum(1 for r in records if r["fatal_action_danger"] and r["fatal_safe_alternative"] is False)
    fatal_total = fatal_reckless + fatal_forced
    action_totals = Counter()
    for r in records:
        action_totals.update(r["action_counts"])
    total_steps = max(1, int(steps_arr.sum()))
    components_mean = {
        key: round(sum(r["reward_components"][key] for r in records) / len(records), 4)
        for key in records[0]["reward_components"]
    }
    body_deaths = [r for r in records if r["end"].startswith("self_body_")]
    return {
        "episodes": len(records),
        "score": {
            "mean": round(float(scores.mean()), 4),
            "median": round(float(np.median(scores)), 4),
            "std": round(float(np.std(scores, ddof=1)), 4) if len(scores) > 1 else 0.0,
            "min": int(scores.min()),
            "max": int(scores.max()),
            "p10": round(float(np.percentile(scores, 10)), 4),
            "p25": round(float(np.percentile(scores, 25)), 4),
            "p75": round(float(np.percentile(scores, 75)), 4),
            "p90": round(float(np.percentile(scores, 90)), 4),
            "zero_scores": int((scores == 0).sum()),
        },
        "steps": {
            "mean": round(float(steps_arr.mean()), 2),
            "median": round(float(np.median(steps_arr)), 2),
            "std": round(float(np.std(steps_arr, ddof=1)), 2) if len(steps_arr) > 1 else 0.0,
            "min": int(steps_arr.min()),
            "max": int(steps_arr.max()),
        },
        "reward": {
            "mean_total": round(float(rewards.mean()), 4),
            "median_total": round(float(np.median(rewards)), 4),
            "components_mean_per_episode": components_mean,
            "distance_shaping_net_mean": round(
                components_mean["distance_reward_positive"] + components_mean["distance_reward_negative"], 4
            ),
        },
        "death_causes": {
            "broad": dict(broad),
            "broad_pct": {k: round(100.0 * v / len(records), 2) for k, v in broad.items()},
            "detailed": dict(causes),
            "detailed_pct": {k: round(100.0 * v / len(records), 2) for k, v in causes.items()},
            "wins": int(causes.get("win", 0)),
        },
        "decision_quality": {
            "danger_steps_total": int(danger_total),
            "reckless_steps": int(reckless),
            "forced_danger_steps": int(forced),
            "reckless_share_of_danger": round(reckless / danger_total if danger_total else 0.0, 4),
            "reckless_steps_per_episode": round(reckless / len(records), 3),
            "forced_steps_per_episode": round(forced / len(records), 3),
            "fatal_danger_episodes": int(fatal_total),
            "fatal_reckless": int(fatal_reckless),
            "fatal_forced": int(fatal_forced),
            "fatal_reckless_share": round(fatal_reckless / fatal_total if fatal_total else 0.0, 4),
            "average_q_gap_mean": round(float(np.mean([r["average_q_gap"] for r in records])), 5),
            "action_distribution": dict(action_totals),
            "action_share": {k: round(v / total_steps, 4) for k, v in action_totals.items()},
            "masked_forced_steps_total": int(sum(r["masked_forced_steps"] for r in records)),
        },
        "loop_and_stuck": {
            "revisited_steps_total": int(sum(r["revisited_steps"] for r in records)),
            "revisited_ratio_mean": round(float(np.mean([r["revisited_ratio"] for r in records])), 4),
            "max_cell_visits_mean": round(float(np.mean([r["max_cell_visits"] for r in records])), 3),
            "max_state_visits_mean": round(float(np.mean([r["max_state_visits"] for r in records])), 3),
            "max_no_food_gap_mean": round(float(np.mean([r["max_no_food_gap"] for r in records])), 2),
            "max_no_food_gap_max": int(max(r["max_no_food_gap"] for r in records)),
            "episodes_gap_ge_60": int(sum(1 for r in records if r["max_no_food_gap"] >= 60)),
            "trapped_steps_total": int(sum(r["trapped_steps"] for r in records)),
            "body_deaths_final_space_mean": round(
                float(np.mean([r["final_space_before_death"] or 0 for r in body_deaths])), 2
            )
            if body_deaths
            else 0.0,
        },
        "per_episode": records,
    }


def evaluate_model(
    model_path: Path,
    label: str,
    *,
    episodes: int = 500,
    seed_start: int = 100000,
    settings_path: Optional[Path] = None,
    threads: int = 1,
) -> Dict[str, Any]:
    torch.set_num_threads(max(1, int(threads)))
    settings_path = settings_path or (PROJECT_ROOT / "data" / "settings.json")
    raw = json.loads(settings_path.read_text(encoding="utf-8"))
    settings = Settings.from_dict(raw)
    settings.validate()
    model_path = Path(model_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    started = time.perf_counter()
    agent, encoder, payload = load_phase3_policy(model_path, settings)
    summary = evaluate_agent(agent, encoder, settings, episodes=episodes, seed_start=seed_start)
    elapsed = time.perf_counter() - started
    summary["model"] = {
        "path": str(model_path.relative_to(PROJECT_ROOT) if model_path.is_relative_to(PROJECT_ROOT) else model_path),
        "label": label,
        "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "architecture": agent.architecture,
        "num_parameters": agent.num_parameters,
        "encoder": payload.get("encoder", "legacy"),
        "action_masking": bool(payload.get("action_masking", False)),
        "trained_episodes": payload.get("trained_episodes"),
        "epsilon": 0.0,
    }
    summary["eval_conditions"] = {
        "seed_start": seed_start,
        "episodes": episodes,
        "threads": threads,
        "max_steps_without_food": settings.training.max_steps_without_food,
        "reward_config": settings.reward.to_dict(),
        "board": [10, 10],
        "policy": "greedy argmax Q (epsilon=0)" + (" with action masking" if agent.action_masking else ""),
    }
    summary["elapsed_seconds"] = round(elapsed, 2)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--settings", default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    model_path = Path(args.model)
    label = args.label or model_path.stem
    summary = evaluate_model(
        model_path,
        label,
        episodes=args.episodes,
        seed_start=args.seed_start,
        settings_path=Path(args.settings) if args.settings else None,
        threads=args.threads,
    )
    out = Path(args.out) if args.out else Path(__file__).resolve().parent / "results" / f"{label}_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.quiet:
        s = summary["score"]
        print(
            f"[{label}] episodes={summary['episodes']} mean={s['mean']:.2f} median={s['median']:.2f} "
            f"std={s['std']:.2f} min={s['min']} max={s['max']} | "
            f"causes={summary['death_causes']['broad']} | "
            f"fatal_reckless={summary['decision_quality']['fatal_reckless']} | "
            f"time={summary['elapsed_seconds']}s -> {out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
