"""Phase 2 evaluation harness for DL Snake policies.

The harness runs a saved policy with a pure greedy action rule (epsilon = 0) on
a deterministic bank of episode seeds.  Every evaluated model sees exactly the
same seeds, the same board and the same environment settings (taken from
``data/settings.json``), so numbers are directly comparable.

For each episode it records:
  * score, steps, termination type and a detailed death-cause class,
  * loop / repetition / no-food-gap / trapped-space metrics,
  * a full decomposition of the episode reward into its shaping components,
  * how often the policy chose an action the state encoder already flagged as
    immediately dangerous while a safe alternative existed.

Run:
    python experiments/evaluate.py --model models/dqn_model.pt --label baseline \
        --episodes 500 --seed-start 100000 \
        --out experiments/results/baseline_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from ai.action_mask import danger_flags_from_states  # noqa: E402
from ai.agent import DQNAgent  # noqa: E402
from ai.state_encoder import StateEncoder, _flood_count, encoder_for_architecture  # noqa: E402
from config import GameConfig, Settings  # noqa: E402
from game.environment import SnakeEnvironment  # noqa: E402
from game.snake import VECTORS, Action, Direction, rotate_direction  # noqa: E402

FEATURE_NAMES = StateEncoder.feature_names


@dataclass
class EpisodeRecord:
    seed: int
    score: int
    steps: int
    end: str  # win | timeout_no_food | wall_* | self_body_*
    death_detail: str
    reward: float
    reward_components: Dict[str, float]
    revisited_steps: int
    revisited_ratio: float
    unique_cells: int
    max_cell_visits: int
    unique_states: int
    max_state_visits: int
    state_repeat_ratio: float
    loop_flag: bool
    max_no_food_gap: int
    trapped_steps: int
    trapped_flag: bool
    min_free_margin: int
    final_space_before_death: Optional[int]
    reckless_steps: int
    forced_danger_steps: int
    fatal_action_danger: Optional[bool]
    fatal_safe_alternative: Optional[bool]
    action_counts: Dict[str, int]
    average_q_gap: float
    initial_food_distance: int


def _manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def load_policy(model_path: Path, settings: Settings, device: str = "cpu") -> DQNAgent:
    """Load either an exported model payload or a full training checkpoint."""
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{model_path} is not a valid payload")
    if "state_dict" in payload:
        agent = DQNAgent.from_model_payload(payload, settings.training, device=device)
    elif "policy_state_dict" in payload:
        agent = DQNAgent.from_checkpoint(payload, settings.training, device=device)
        agent.epsilon = float(settings.training.epsilon_min)
    else:
        raise ValueError(f"Unknown model payload in {model_path}")
    agent.epsilon = 0.0  # pure greedy policy: epsilon = 0
    return agent


def _empty_components() -> Dict[str, float]:
    return {
        "food_reward": 0.0,
        "win_reward": 0.0,
        "death_penalty": 0.0,
        "step_penalty": 0.0,
        "distance_reward_positive": 0.0,
        "distance_reward_negative": 0.0,
        "repeat_penalty": 0.0,
        "truncation_penalty": 0.0,
    }


def evaluate_episode(
    agent: DQNAgent,
    settings: Settings,
    seed: int,
) -> Tuple[EpisodeRecord, np.ndarray]:
    """Run one greedy episode and return its metrics plus per-step features."""
    game_config = GameConfig()
    try:
        encoder = encoder_for_architecture(
            agent.architecture, game_config.width, game_config.height
        )
    except ValueError:
        encoder = StateEncoder()
    env = SnakeEnvironment.from_settings(settings, seed=seed, encoder=encoder)
    observation = env.reset()
    game = env.game
    rc = env.reward_config
    features_seen: List[np.ndarray] = []

    components = _empty_components()
    total_reward = 0.0
    action_counts = Counter()
    state_visits: Counter = Counter()
    cell_visits: Counter = Counter()
    unique_cells = set()
    unique_cells.add(game.snake.head)
    revisited_steps = 0
    reckless_steps = 0
    forced_danger_steps = 0
    max_no_food_gap = 0
    trapped_steps = 0
    min_free_margin = 10**9
    fatal_action_danger: Optional[bool] = None
    fatal_safe_alternative: Optional[bool] = None
    q_gaps: List[float] = []
    initial_food_distance = _manhattan(game.snake.head, game.food) if game.food is not None else 0
    final_space_before_death: Optional[int] = None
    end = "unknown"
    death_detail = ""

    while True:
        obs_before = np.asarray(observation, dtype=np.float32)
        features_seen.append(obs_before.copy())
        head = game.snake.head
        direction = int(game.snake.direction)
        state_visits[(head[0], head[1], direction)] += 1

        # Greedy argmax is exactly what select_action(greedy=True) returns; the
        # Q-values are computed once here so they can also be logged.
        q_values = agent.q_values(obs_before)
        action = int(np.argmax(q_values))
        action_counts[Action(action).name] += 1
        if len(q_values) >= 2:
            sorted_q = np.sort(q_values)
            q_gaps.append(float(sorted_q[-1] - sorted_q[-2]))

        danger_flags = danger_flags_from_states(obs_before, agent.architecture)
        dangers = tuple(1.0 if bool(flag) else 0.0 for flag in danger_flags)
        chosen_danger = dangers[action] >= 0.5
        safe_alternative = any(dangers[i] < 0.5 for i in range(3) if i != action)
        if chosen_danger:
            if safe_alternative:
                reckless_steps += 1
            else:
                forced_danger_steps += 1

        previous_food = game.food
        previous_distance = (
            _manhattan(head, previous_food) if previous_food is not None else 0
        )
        intended_direction = rotate_direction(Direction(direction), Action(action))
        vx, vy = VECTORS[int(intended_direction)]
        attempted_head = (head[0] + vx, head[1] + vy)
        pre_space, pre_length = _space_and_length(game)

        output = env.step(action)
        info = output.info
        total_reward += float(output.reward)

        # ---- reward decomposition (mirrors the environment's own formula) --
        if info.get("ate_food"):
            components["food_reward"] += rc.food_reward
            if info.get("won"):
                components["win_reward"] += rc.win_reward
        elif info.get("collision") not in (None, "none"):
            components["death_penalty"] -= rc.death_penalty
        else:
            components["step_penalty"] -= rc.step_penalty
            if previous_food is not None:
                new_distance = _manhattan(game.snake.head, previous_food)
                delta = previous_distance - new_distance
                shaped = rc.distance_reward * delta
                if shaped >= 0:
                    components["distance_reward_positive"] += shaped
                else:
                    components["distance_reward_negative"] += shaped
            if info.get("revisited"):
                components["repeat_penalty"] -= rc.repeat_penalty
                revisited_steps += 1
        if output.truncated:
            components["truncation_penalty"] -= rc.truncation_penalty

        # ---- behaviour tracking -------------------------------------------
        unique_cells.add(game.snake.head)
        cell_visits[game.snake.head] += 1
        gap = int(game.steps_since_food)
        max_no_food_gap = max(max_no_food_gap, gap)
        space_now, length_now = _space_and_length(game)
        margin = space_now - length_now
        min_free_margin = min(min_free_margin, margin)
        if space_now < length_now:
            trapped_steps += 1

        done = bool(output.terminated or output.truncated)
        observation = output.observation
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
                fatal_action_danger = bool(chosen_danger)
                fatal_safe_alternative = bool(safe_alternative) if chosen_danger else None
            break

    steps = max(1, int(game.steps))
    max_state_visits = max(state_visits.values()) if state_visits else 0
    max_cell_visits = max(cell_visits.values()) if cell_visits else 0
    unique_states = len(state_visits)
    state_repeat_ratio = 1.0 - (unique_states / steps)
    revisited_ratio = revisited_steps / steps
    loop_flag = bool(max_state_visits >= 4 or revisited_ratio >= 0.25 or max_cell_visits >= 6)

    record = EpisodeRecord(
        seed=seed,
        score=int(game.score),
        steps=int(game.steps),
        end=end,
        death_detail=death_detail,
        reward=round(total_reward, 4),
        reward_components={k: round(v, 4) for k, v in components.items()},
        revisited_steps=int(revisited_steps),
        revisited_ratio=round(revisited_ratio, 4),
        unique_cells=len(unique_cells),
        max_cell_visits=int(max_cell_visits),
        unique_states=int(unique_states),
        max_state_visits=int(max_state_visits),
        state_repeat_ratio=round(state_repeat_ratio, 4),
        loop_flag=loop_flag,
        max_no_food_gap=int(max_no_food_gap),
        trapped_steps=int(trapped_steps),
        trapped_flag=bool(trapped_steps > 0),
        min_free_margin=int(min_free_margin),
        final_space_before_death=final_space_before_death,
        reckless_steps=int(reckless_steps),
        forced_danger_steps=int(forced_danger_steps),
        fatal_action_danger=fatal_action_danger,
        fatal_safe_alternative=fatal_safe_alternative,
        action_counts={k: int(v) for k, v in action_counts.items()},
        average_q_gap=round(float(np.mean(q_gaps)), 5) if q_gaps else 0.0,
        initial_food_distance=int(initial_food_distance),
    )
    return record, np.asarray(features_seen, dtype=np.float32)


def _space_and_length(game) -> Tuple[int, int]:
    """Reachable free space from the head and current snake length."""
    body = game.snake.cells()
    space = _flood_count(body[0], set(body[1:]), game.width, game.height)
    return int(space), int(len(body))


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def summarize(records: List[EpisodeRecord], features: np.ndarray) -> Dict[str, Any]:
    scores = np.asarray([r.score for r in records], dtype=np.float64)
    steps = np.asarray([r.steps for r in records], dtype=np.float64)
    rewards = np.asarray([r.reward for r in records], dtype=np.float64)
    causes = Counter(r.end for r in records)
    broad = Counter()
    for cause in causes:
        if cause == "win":
            broad["win"] += causes[cause]
        elif cause == "timeout_no_food":
            broad["timeout_no_food"] += causes[cause]
        elif cause.startswith("wall_"):
            broad["wall"] += causes[cause]
        elif cause.startswith("self_body_"):
            broad["self_collision"] += causes[cause]
        else:
            broad["other"] += causes[cause]

    total_steps = max(1, int(steps.sum()))
    action_totals = Counter()
    for r in records:
        action_totals.update(r.action_counts)
    reckless = sum(r.reckless_steps for r in records)
    forced = sum(r.forced_danger_steps for r in records)
    danger_total = reckless + forced
    fatal_reckless = sum(1 for r in records if r.fatal_action_danger and r.fatal_safe_alternative)
    fatal_forced = sum(1 for r in records if r.fatal_action_danger and r.fatal_safe_alternative is False)
    fatal_total = fatal_reckless + fatal_forced
    shape_net = sum(
        r.reward_components["distance_reward_positive"] + r.reward_components["distance_reward_negative"]
        for r in records
    )
    components = {}
    for key in _empty_components():
        components[key] = _round(sum(r.reward_components[key] for r in records) / len(records), 4)

    feature_ok = bool(features.size) and features.shape[1] == len(FEATURE_NAMES)
    feature_mean = features.mean(axis=0) if feature_ok else np.zeros(len(FEATURE_NAMES))
    feature_std = features.std(axis=0) if feature_ok else np.zeros(len(FEATURE_NAMES))
    feature_p05 = np.percentile(features, 5, axis=0) if feature_ok else np.zeros(len(FEATURE_NAMES))
    feature_p95 = np.percentile(features, 95, axis=0) if feature_ok else np.zeros(len(FEATURE_NAMES))

    trapped_episodes = [r for r in records if r.trapped_flag]
    body_deaths = [r for r in records if r.end.startswith("self_body_")]

    return {
        "episodes": len(records),
        "score": {
            "mean": _round(scores.mean()),
            "median": _round(float(np.median(scores))),
            "std": _round(float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0),
            "min": int(scores.min()) if len(scores) else 0,
            "max": int(scores.max()) if len(scores) else 0,
            "p10": _round(float(np.percentile(scores, 10))),
            "p25": _round(float(np.percentile(scores, 25))),
            "p75": _round(float(np.percentile(scores, 75))),
            "p90": _round(float(np.percentile(scores, 90))),
            "zero_scores": int((scores == 0).sum()),
        },
        "steps": {
            "mean": _round(steps.mean(), 2),
            "median": _round(float(np.median(steps)), 2),
            "std": _round(float(np.std(steps, ddof=1)) if len(steps) > 1 else 0.0, 2),
            "min": int(steps.min()) if len(steps) else 0,
            "max": int(steps.max()) if len(steps) else 0,
        },
        "reward": {
            "mean_total": _round(rewards.mean(), 4),
            "median_total": _round(float(np.median(rewards)), 4),
            "components_mean_per_episode": components,
            "distance_shaping_net_mean": _round(shape_net / len(records), 4),
        },
        "death_causes": {
            "broad": dict(broad),
            "broad_pct": {
                k: _round(100.0 * v / len(records), 2) for k, v in broad.items()
            },
            "detailed": dict(causes),
            "detailed_pct": {
                k: _round(100.0 * v / len(records), 2) for k, v in causes.items()
            },
        },
        "loop_and_stuck": {
            "revisited_steps_total": int(sum(r.revisited_steps for r in records)),
            "revisited_ratio_mean": _round(float(np.mean([r.revisited_ratio for r in records])), 4),
            "episodes_with_any_revisit": int(sum(1 for r in records if r.revisited_steps > 0)),
            "max_state_visits_mean": _round(float(np.mean([r.max_state_visits for r in records])), 3),
            "max_state_visits_median": _round(float(np.median([r.max_state_visits for r in records])), 3),
            "max_state_visits_max": int(max(r.max_state_visits for r in records)),
            "max_cell_visits_mean": _round(float(np.mean([r.max_cell_visits for r in records])), 3),
            "state_repeat_ratio_mean": _round(float(np.mean([r.state_repeat_ratio for r in records])), 4),
            "loop_episodes": int(sum(1 for r in records if r.loop_flag)),
            "loop_episode_pct": _round(100.0 * sum(1 for r in records if r.loop_flag) / len(records), 2),
            "max_no_food_gap_mean": _round(float(np.mean([r.max_no_food_gap for r in records])), 2),
            "max_no_food_gap_max": int(max(r.max_no_food_gap for r in records)),
            "episodes_gap_ge_60": int(sum(1 for r in records if r.max_no_food_gap >= 60)),
            "episodes_gap_ge_100": int(sum(1 for r in records if r.max_no_food_gap >= 100)),
            "trapped_episodes": len(trapped_episodes),
            "trapped_episode_pct": _round(100.0 * len(trapped_episodes) / len(records), 2),
            "trapped_steps_total": int(sum(r.trapped_steps for r in records)),
            "min_free_margin_mean": _round(float(np.mean([r.min_free_margin for r in records])), 2),
            "body_deaths_with_trap": int(sum(1 for r in body_deaths if r.trapped_flag)),
            "body_deaths_final_space_mean": _round(
                float(np.mean([r.final_space_before_death or 0 for r in body_deaths])), 2
            )
            if body_deaths
            else 0.0,
        },
        "decision_quality": {
            "danger_steps_total": int(danger_total),
            "reckless_steps": int(reckless),
            "forced_danger_steps": int(forced),
            "reckless_share_of_danger": _round(
                reckless / danger_total if danger_total else 0.0, 4
            ),
            "reckless_steps_per_episode": _round(reckless / len(records), 3),
            "forced_steps_per_episode": _round(forced / len(records), 3),
            "fatal_danger_episodes": int(fatal_total),
            "fatal_reckless": int(fatal_reckless),
            "fatal_forced": int(fatal_forced),
            "fatal_reckless_share": _round(fatal_reckless / fatal_total if fatal_total else 0.0, 4),
            "average_q_gap_mean": _round(float(np.mean([r.average_q_gap for r in records])), 5),
            "action_distribution": dict(action_totals),
            "action_share": {
                k: _round(v / total_steps, 4) for k, v in action_totals.items()
            },
        },
        "encoder_features": {
            "mean": {n: _round(v) for n, v in zip(FEATURE_NAMES, feature_mean)},
            "std": {n: _round(v) for n, v in zip(FEATURE_NAMES, feature_std)},
            "p05": {n: _round(v) for n, v in zip(FEATURE_NAMES, feature_p05)},
            "p95": {n: _round(v) for n, v in zip(FEATURE_NAMES, feature_p95)},
            "steps_total": int(features.shape[0]) if features.size else 0,
        },
    }


def evaluate_model(
    model_path: Path,
    label: str,
    episodes: int = 500,
    seed_start: int = 100000,
    settings_path: Optional[Path] = None,
    threads: int = 1,
) -> Dict[str, Any]:
    """Evaluate *model_path* greedily on seeds ``seed_start .. seed_start+episodes-1``."""
    torch.set_num_threads(max(1, int(threads)))
    settings_path = settings_path or (PROJECT_ROOT / "data" / "settings.json")
    if settings_path.exists():
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
        settings = Settings.from_dict(raw)
    else:
        settings = Settings()
    settings.validate()
    model_path = Path(model_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    started = time.perf_counter()
    agent = load_policy(model_path, settings)
    records: List[EpisodeRecord] = []
    all_features: List[np.ndarray] = []
    for seed in range(seed_start, seed_start + episodes):
        record, features = evaluate_episode(agent, settings, seed)
        records.append(record)
        all_features.append(features)
    elapsed = time.perf_counter() - started
    features_array = np.concatenate(all_features, axis=0) if all_features else np.zeros((0, len(FEATURE_NAMES)))
    summary = summarize(records, features_array)
    summary["model"] = {}
    summary["model"]["path"] = str(model_path.relative_to(PROJECT_ROOT) if model_path.is_relative_to(PROJECT_ROOT) else model_path)
    summary["model"]["label"] = label
    summary["model"]["size_bytes"] = model_path.stat().st_size
    summary["model"]["sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    summary["model"]["architecture"] = agent.architecture
    summary["model"]["num_parameters"] = agent.num_parameters
    summary["model"]["epsilon"] = 0.0
    summary["eval_conditions"] = {
        "seed_start": seed_start,
        "episodes": episodes,
        "threads": threads,
        "max_steps_without_food": settings.training.max_steps_without_food,
        "reward_config": settings.reward.to_dict(),
        "board": [10, 10],
        "policy": "greedy argmax Q (epsilon=0)",
    }
    summary["elapsed_seconds"] = round(elapsed, 2)
    summary["per_episode"] = [asdict(r) for r in records]
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a DL Snake policy greedily on fixed seeds.")
    parser.add_argument("--model", default="models/dqn_model.pt", help="Model or checkpoint path.")
    parser.add_argument("--label", default=None, help="Label stored in the result JSON.")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=100000)
    parser.add_argument("--settings", default=None, help="Settings JSON (default: data/settings.json).")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default=None, help="Result JSON path.")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    label = args.label or model_path.stem
    summary = evaluate_model(
        model_path=model_path,
        label=label,
        episodes=args.episodes,
        seed_start=args.seed_start,
        settings_path=Path(args.settings) if args.settings else None,
        threads=args.threads,
    )
    out = Path(args.out) if args.out else PROJECT_ROOT / "experiments" / "results" / f"{label}_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.quiet:
        score = summary["score"]
        print(
            f"[{label}] episodes={summary['episodes']} "
            f"mean={score['mean']:.2f} median={score['median']:.2f} std={score['std']:.2f} "
            f"min={score['min']} max={score['max']} | "
            f"causes={summary['death_causes']['broad']} | "
            f"time={summary['elapsed_seconds']}s -> {out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
