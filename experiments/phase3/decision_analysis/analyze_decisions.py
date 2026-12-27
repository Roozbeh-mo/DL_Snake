"""Phase 3 decision analysis: capture decisions that end in death.

For every terminal decision (and especially every fatal "reckless" decision
where a safe alternative existed) it records:
  state before the move, chosen action, Q-values of all three actions,
  number of safe moves, obstacle distances, snake length, current score,
  death cause, and whether a safe alternative existed.

Run:
    python experiments/phase3/decision_analysis/analyze_decisions.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS_DIR = Path(__file__).resolve().parents[2]
for entry in (str(PROJECT_ROOT), str(EXPERIMENTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch  # noqa: E402

from config import Settings  # noqa: E402
from evaluate import _manhattan, load_policy  # noqa: E402
from game.environment import SnakeEnvironment  # noqa: E402
from game.snake import Action, Direction, VECTORS, rotate_direction  # noqa: E402

ACTION_NAMES = {int(Action.STRAIGHT): "STRAIGHT", int(Action.RIGHT): "RIGHT", int(Action.LEFT): "LEFT"}


def _wall_side(attempted_head: tuple[int, int], width: int, height: int) -> str:
    if attempted_head[0] < 0:
        return "left"
    if attempted_head[0] >= width:
        return "right"
    if attempted_head[1] < 0:
        return "top"
    return "bottom"


def analyze_model(model_path: Path, label: str, episodes: int, seed_start: int) -> Dict[str, Any]:
    torch.set_num_threads(1)
    settings = Settings.from_dict(
        json.loads((PROJECT_ROOT / "data" / "settings.json").read_text(encoding="utf-8"))
    )
    agent = load_policy(model_path, settings)
    terminal_decisions: List[Dict[str, Any]] = []
    reckless_samples: List[Dict[str, Any]] = []
    total_steps = 0
    total_reckless_steps = 0
    total_forced_steps = 0

    for seed in range(seed_start, seed_start + episodes):
        env = SnakeEnvironment.from_settings(settings, seed=seed)
        obs = env.reset()
        game = env.game
        while True:
            obs_arr = np.asarray(obs, dtype=np.float32)
            head = tuple(game.snake.head)
            body = list(game.snake.cells())
            direction = int(game.snake.direction)
            q = agent.q_values(obs_arr)
            action = int(np.argmax(q))
            dangers = [float(obs_arr[i]) for i in range(3)]
            safe_actions = [i for i in range(3) if dangers[i] < 0.5]
            chosen_danger = dangers[action] >= 0.5
            safe_alternative = any(i != action for i in safe_actions)
            max_cells = float(game.width * game.height)
            intended = rotate_direction(Direction(direction), Action(action))
            vx, vy = VECTORS[int(intended)]
            attempted_head = (head[0] + vx, head[1] + vy)
            q_safe = [float(q[i]) for i in safe_actions]
            best_safe_q = max(q_safe) if q_safe else None
            record = {
                "seed": seed,
                "step": int(game.steps),
                "score": int(game.score),
                "steps_since_food": int(game.steps_since_food),
                "snake_length": len(body),
                "head": list(head),
                "direction": direction,
                "food": list(game.food) if game.food is not None else None,
                "state": [round(float(x), 6) for x in obs_arr],
                "action": action,
                "action_name": ACTION_NAMES[action],
                "q_values": [round(float(x), 6) for x in q],
                "safe_action_ids": safe_actions,
                "safe_action_names": [ACTION_NAMES[i] for i in safe_actions],
                "n_safe_actions": len(safe_actions),
                "danger_flags": [int(d >= 0.5) for d in dangers],
                "chosen_was_dangerous": bool(chosen_danger),
                "safe_alternative_exists": bool(safe_alternative),
                "obstacle_distance_cells": {
                    "straight": round(float(obs_arr[3]) * max(game.width, game.height), 2),
                    "right": round(float(obs_arr[4]) * max(game.width, game.height), 2),
                    "left": round(float(obs_arr[5]) * max(game.width, game.height), 2),
                },
                "reachable_space_now_cells": round(float(obs_arr[16]) * max_cells),
                "reachable_space_after_actions_cells": {
                    "straight": round(float(obs_arr[13]) * max_cells),
                    "right": round(float(obs_arr[14]) * max_cells),
                    "left": round(float(obs_arr[15]) * max_cells),
                },
                "chosen_q_minus_best_safe_q": round(
                    float(q[action]) - best_safe_q if best_safe_q is not None else 0.0, 6
                ),
                "board_ascii": game.render_ascii(),
            }
            if chosen_danger:
                if safe_alternative:
                    total_reckless_steps += 1
                else:
                    total_forced_steps += 1
            total_steps += 1

            out = env.step(action)
            done = bool(out.terminated or out.truncated)
            if done:
                if out.info.get("won"):
                    cause = "win"
                elif out.truncated:
                    cause = "timeout_no_food"
                elif out.info.get("collision") == "wall":
                    cause = f"wall_{_wall_side(attempted_head, game.width, game.height)}"
                elif out.info.get("collision") == "body":
                    idx = body.index(attempted_head) if attempted_head in body else -1
                    if idx >= 0 and idx <= 2:
                        zone = "near_head"
                    elif idx >= 0 and idx >= len(body) - 2:
                        zone = "tail_area"
                    else:
                        zone = "mid_body"
                    cause = f"self_body_{zone}"
                else:
                    cause = "other"
                record["end_cause"] = cause
                record["is_fatal_reckless"] = bool(
                    out.info.get("collision") not in (None, "none") and chosen_danger and safe_alternative
                )
                record["is_fatal_forced"] = bool(
                    out.info.get("collision") not in (None, "none") and chosen_danger and not safe_alternative
                )
                terminal_decisions.append(record)
                if record["is_fatal_reckless"]:
                    reckless_samples.append(record)
                break
            obs = out.observation

    def summarize(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {"count": 0}
        margins = [x["chosen_q_minus_best_safe_q"] for x in items]
        causes = Counter(x["end_cause"] for x in items)
        action_counts = Counter(x["action_name"] for x in items)
        best_safe_counts = Counter()
        for item in items:
            safe_q = [item["q_values"][i] for i in item["safe_action_ids"]]
            if safe_q:
                best_idx = item["safe_action_ids"][int(np.argmax(safe_q))]
                best_safe_counts[ACTION_NAMES[best_idx]] += 1
        n_safe_counts = Counter(x["n_safe_actions"] for x in items)
        q_gaps = []
        for item in items:
            qs = sorted(item["q_values"], reverse=True)
            q_gaps.append(qs[0] - qs[1])
        lengths = [x["snake_length"] for x in items]
        scores = [x["score"] for x in items]
        return {
            "count": len(items),
            "death_causes": dict(causes),
            "chosen_action_counts": dict(action_counts),
            "best_safe_action_counts": dict(best_safe_counts),
            "n_safe_actions_counts": {str(k): v for k, v in sorted(n_safe_counts.items())},
            "mean_chosen_q": round(float(np.mean([x["q_values"][x["action"]] for x in items])), 4),
            "mean_best_safe_q": round(
                float(np.mean([max(x["q_values"][i] for i in x["safe_action_ids"]) for x in items if x["safe_action_ids"]])), 4
            ),
            "mean_chosen_q_minus_best_safe_q": round(float(np.mean(margins)), 4),
            "median_chosen_q_minus_best_safe_q": round(float(statistics.median(margins)), 4),
            "mean_q_gap_top2": round(float(np.mean(q_gaps)), 4),
            "mean_snake_length": round(float(np.mean(lengths)), 2),
            "mean_score": round(float(np.mean(scores)), 2),
            "mean_obstacle_distance_straight": round(
                float(np.mean([x["obstacle_distance_cells"]["straight"] for x in items])), 2
            ),
            "mean_obstacle_distance_right": round(
                float(np.mean([x["obstacle_distance_cells"]["right"] for x in items])), 2
            ),
            "mean_obstacle_distance_left": round(
                float(np.mean([x["obstacle_distance_cells"]["left"] for x in items])), 2
            ),
            "examples": items[:5],
        }

    summary = {
        "label": label,
        "model": str(model_path),
        "episodes": episodes,
        "seed_start": seed_start,
        "total_steps": total_steps,
        "terminal_decisions": len(terminal_decisions),
        "reckless_terminal_decisions": len(reckless_samples),
        "fatal_reckless_share_of_episodes": round(len(reckless_samples) / episodes, 4),
        "total_reckless_steps": total_reckless_steps,
        "total_forced_danger_steps": total_forced_steps,
        "all_reckless_terminal": summarize(reckless_samples),
        "by_end_cause": {
            cause: summarize([x for x in reckless_samples if x["end_cause"] == cause])
            for cause in sorted(set(x["end_cause"] for x in reckless_samples))
        },
    }
    return {
        "summary": summary,
        "terminal_decisions": terminal_decisions,
        "reckless_samples": reckless_samples,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="models/dqn_model.pt")
    parser.add_argument("--stage2-best", default="models/optimized/dqn_model_stage2_best.pt")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument(
        "--out-dir", default=str(Path(__file__).resolve().parent)
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summaries: Dict[str, Any] = {}
    for label, model in (("baseline", args.baseline), ("stage2_gamma099", args.stage2_best)):
        model_path = Path(model)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        result = analyze_model(model_path, label, args.episodes, args.seed_start)
        all_summaries[label] = result["summary"]
        # Save all terminal decisions and the reckless subset (at least 100 samples each model).
        with (out_dir / f"{label}_terminal_decisions.jsonl").open("w", encoding="utf-8") as fh:
            for item in result["terminal_decisions"]:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        with (out_dir / f"{label}_reckless_decisions.jsonl").open("w", encoding="utf-8") as fh:
            for item in result["reckless_samples"]:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        (out_dir / f"{label}_summary.json").write_text(
            json.dumps(result["summary"], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[{label}] terminal={result['summary']['terminal_decisions']} "
            f"reckless={result['summary']['reckless_terminal_decisions']} "
            f"mean_q_margin={result['summary']['all_reckless_terminal'].get('mean_chosen_q_minus_best_safe_q')} "
            f"mean_len={result['summary']['all_reckless_terminal'].get('mean_snake_length')}"
        )
    (out_dir / "summary.json").write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
