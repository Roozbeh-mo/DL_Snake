"""Focused loop / repetition / dead-end analysis for a greedy policy.

Detects:
  * exact state cycles (head + direction + body + food repeats, which means a
    deterministic greedy policy is trapped in a loop until the timeout),
  * near-loops (long no-food gaps and high cell/state revisit ratios),
  * dead ends (final decision had no safe action, or reachable free space was
    smaller than the snake length).

Run:
    python experiments/analyze_loops.py --model models/dqn_model.pt \
        --label baseline --episodes 500 --seed-start 100000 \
        --out experiments/results/baseline_loops.json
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

EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENTS_DIR.parent
for entry in (str(PROJECT_ROOT), str(EXPERIMENTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import torch  # noqa: E402

from config import Settings  # noqa: E402
from evaluate import load_policy  # noqa: E402
from game.environment import SnakeEnvironment  # noqa: E402
from game.snake import Action, Direction, VECTORS, rotate_direction  # noqa: E402


def analyze(model_path: Path, episodes: int, seed_start: int) -> Dict[str, Any]:
    torch.set_num_threads(1)
    settings = Settings.from_dict(
        json.loads((PROJECT_ROOT / "data" / "settings.json").read_text(encoding="utf-8"))
    )
    agent = load_policy(model_path, settings)
    records: List[Dict[str, Any]] = []

    for seed in range(seed_start, seed_start + episodes):
        env = SnakeEnvironment.from_settings(settings, seed=seed)
        obs = env.reset()
        game = env.game
        seen: Dict[Any, int] = {}
        first_repeat_step: Optional[int] = None
        cycle_length: Optional[int] = None
        repeated_steps = 0
        revisit_steps = 0
        head_visits: Counter = Counter()
        max_gap = 0
        trapped_steps = 0
        final_info: Dict[str, Any] = {}

        while True:
            obs_arr = np.asarray(obs, dtype=np.float32)
            head = game.snake.head
            direction = int(game.snake.direction)
            state_key = (head, direction, tuple(game.snake.body), game.food)
            if state_key in seen and first_repeat_step is None:
                first_repeat_step = int(game.steps)
                cycle_length = int(game.steps) - seen[state_key]
            seen[state_key] = int(game.steps)
            head_visits[head] += 1

            q = agent.q_values(obs_arr)
            action = int(np.argmax(q))
            dangers = (float(obs_arr[0]), float(obs_arr[1]), float(obs_arr[2]))
            chosen_danger = dangers[action] >= 0.5
            safe_alt = any(dangers[i] < 0.5 for i in range(3) if i != action)
            intended = rotate_direction(Direction(direction), Action(action))
            vx, vy = VECTORS[int(intended)]
            attempted_head = (head[0] + vx, head[1] + vy)
            pre_space = round(float(obs_arr[16]) * 100)
            pre_length = round(float(obs_arr[17]) * 100)

            out = env.step(action)
            if out.info.get("revisited"):
                revisit_steps += 1
            max_gap = max(max_gap, int(game.steps_since_food))
            space_now = round(float(out.observation[16]) * 100)
            length_now = round(float(out.observation[17]) * 100)
            if space_now < length_now:
                trapped_steps += 1
            done = bool(out.terminated or out.truncated)
            obs = out.observation
            if done:
                if out.info.get("won"):
                    end = "win"
                elif out.truncated:
                    end = "timeout_no_food"
                elif out.info.get("collision") == "wall":
                    if attempted_head[0] < 0:
                        side = "left"
                    elif attempted_head[0] >= game.width:
                        side = "right"
                    elif attempted_head[1] < 0:
                        side = "top"
                    else:
                        side = "bottom"
                    end = f"wall_{side}"
                elif out.info.get("collision") == "body":
                    end = "self_body"
                else:
                    end = "collision_other"
                final_info = {
                    "end": end,
                    "pre_space": pre_space,
                    "pre_length": pre_length,
                    "chosen_danger": chosen_danger,
                    "safe_alternative": safe_alt,
                    "intended_direction": int(intended),
                }
                break

        steps = max(1, int(game.steps))
        records.append(
            {
                "seed": seed,
                "score": int(game.score),
                "steps": int(game.steps),
                "end": final_info.get("end"),
                "exact_state_repeat": first_repeat_step is not None,
                "first_repeat_step": first_repeat_step,
                "cycle_length": cycle_length,
                "revisit_steps": revisit_steps,
                "revisit_ratio": round(revisit_steps / steps, 4),
                "max_head_cell_visits": int(max(head_visits.values())),
                "max_no_food_gap": max_gap,
                "trapped_steps": trapped_steps,
                "final_space": final_info.get("pre_space"),
                "final_length": final_info.get("pre_length"),
                "final_space_ratio": round(
                    (final_info.get("pre_space") or 0) / max(1, final_info.get("pre_length") or 1), 4
                ),
                "final_all_actions_dangerous": bool(
                    final_info.get("chosen_danger") and not final_info.get("safe_alternative")
                ),
                "final_chosen_dangerous_with_safe_alt": bool(
                    final_info.get("chosen_danger") and final_info.get("safe_alternative")
                ),
            }
        )

    exact = [r for r in records if r["exact_state_repeat"]]
    non_timeout = [r for r in records if r["end"] != "timeout_no_food"]
    repeat_seeds = {r["seed"] for r in exact}
    # Long-gap episodes: no food for >= 60 steps at least once.
    long_gap = [r for r in records if r["max_no_food_gap"] >= 60]
    cycles = Counter(r["cycle_length"] for r in exact)
    final_space_ratios = [r["final_space_ratio"] for r in records]
    body_or_wall = [r for r in records if r["end"] == "self_body" or str(r["end"]).startswith("wall_")]
    dead_end = [r for r in body_or_wall if r["final_all_actions_dangerous"]]
    reckless_final = [r for r in body_or_wall if r["final_chosen_dangerous_with_safe_alt"]]
    small_space = [r for r in records if r["final_space_ratio"] < 0.5]

    summary = {
        "model": str(model_path),
        "episodes": episodes,
        "seed_start": seed_start,
        "exact_state_loop_episodes": len(exact),
        "exact_state_loop_pct": round(100.0 * len(exact) / episodes, 2),
        "exact_loop_seeds": [r["seed"] for r in exact],
        "exact_loop_cycle_lengths": dict(cycles),
        "exact_loop_mean_score": round(statistics.mean([r["score"] for r in exact]), 2) if exact else None,
        "revisit_gt_10pct_episodes": sum(1 for r in records if r["revisit_ratio"] > 0.10),
        "revisit_gt_25pct_episodes": sum(1 for r in records if r["revisit_ratio"] > 0.25),
        "max_revisit_ratio": max(r["revisit_ratio"] for r in records),
        "episodes_gap_ge_60": len(long_gap),
        "episodes_gap_ge_60_causes": dict(Counter(r["end"] for r in long_gap)),
        "max_no_food_gap_max": max(r["max_no_food_gap"] for r in records),
        "final_decision_danger_only_forced": len(dead_end),
        "final_decision_reckless_with_safe_alt": len(reckless_final),
        "final_decision_total_deaths": len(body_or_wall),
        "final_space_lt_half_length_episodes": len(small_space),
        "final_space_ratio_median": round(float(statistics.median(final_space_ratios)), 3),
        "final_space_ratio_lt_025": sum(1 for x in final_space_ratios if x < 0.25),
        "records": records,
    }
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/dqn_model.pt")
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    summary = analyze(model_path, args.episodes, args.seed_start)
    out = (
        Path(args.out)
        if args.out
        else EXPERIMENTS_DIR / "results" / f"{args.label}_loops.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {k: v for k, v in summary.items() if k != "records"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
