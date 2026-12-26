"""Tests for Phase 3 additions: extended encoder, action masking, reward wrapper."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "experiments" / "phase3" / "reward_engineering") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "phase3" / "reward_engineering"))

from ai.action_mask import legal_action_mask_from_observation, select_masked_action
from ai.agent import DQNAgent
from ai.model import DQNetwork
from ai.replay_buffer import ReplayBatch
from ai.state_encoder import (
    EXTENDED_STATE_DIM,
    ExtendedStateEncoder,
    StateEncoder,
)
from config import RewardConfig, TrainingConfig
from game.environment import SnakeEnvironment
from game.snake import Action, Direction, Snake


def _config(**overrides) -> TrainingConfig:
    values = dict(
        neurons=8,
        hidden_layers=1,
        batch_size=8,
        replay_capacity=100,
        learning_starts=0,
        target_update_freq=500,
        episodes=1,
    )
    values.update(overrides)
    cfg = TrainingConfig(**values)
    cfg.validate()
    return cfg


def _empty_env(**reward) -> SnakeEnvironment:
    values = dict(
        food_reward=10.0,
        death_penalty=10.0,
        step_penalty=0.0,
        distance_reward=0.0,
        repeat_penalty=0.0,
        truncation_penalty=0.0,
        win_reward=0.0,
    )
    values.update(reward)
    return SnakeEnvironment(reward_config=RewardConfig(**values), max_steps_without_food=120, seed=7)


# --------------------------------------------------------------------------- #
# Extended state encoder
# --------------------------------------------------------------------------- #
def test_extended_encoder_shape_and_legacy_prefix():
    env = SnakeEnvironment(seed=7)
    game = env.game
    legacy = StateEncoder().encode(game)
    encoder = ExtendedStateEncoder()
    extended = encoder.encode(game)
    assert extended.shape == (EXTENDED_STATE_DIM,) == (27,)
    assert extended.dtype == np.float32
    assert np.all(np.isfinite(extended))
    assert np.allclose(extended[:18], legacy, atol=1e-6)
    assert encoder.state_dim == 27
    assert len(encoder.feature_names) == 27
    named = encoder.describe(extended)
    assert list(named.keys()) == list(encoder.feature_names)
    assert list(StateEncoder.feature_names) == list(encoder.feature_names[:18])


def test_extended_encoder_body_tail_and_hunger_features():
    game = _empty_env().game
    # Head at (5,5) facing RIGHT, body blocks straight at (8,5), tail at (4,5).
    game.snake = Snake([(5, 5), (7, 5), (8, 5), (8, 4), (4, 5)], Direction.RIGHT)
    game.food = None
    game.steps_since_food = 60
    named = ExtendedStateEncoder().describe(ExtendedStateEncoder().encode(game))
    # Straight ray: (6,5) free, (7,5) body -> distance 2 cells.
    assert named["body_clear_straight"] == pytest.approx(0.2)
    # Right ray (DOWN): no body -> 0.0; left ray (UP): no body -> 0.0.
    assert named["body_clear_right"] == 0.0 and named["body_clear_left"] == 0.0
    assert named["tail_distance"] == pytest.approx(1 / np.hypot(9, 9))
    assert named["hunger_pressure"] == pytest.approx(0.5)
    # All four neighbours of the head are free: the tail cell (4,5) is not in
    # blocking = body[:-1] because the tail vacates on the next move.
    assert named["free_4_neighbors"] == pytest.approx(1.0)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_extended_encoder_is_rotation_invariant(turns):
    size = 10

    def rotate(cell):
        x, y = cell
        for _ in range(turns):
            x, y = size - 1 - y, x
        return (x, y)

    cells = [(5, 5), (6, 5), (6, 6), (5, 6), (4, 6)]
    food = (7, 3)
    direction = Direction((int(Direction.RIGHT) + turns) % 4)

    base = _empty_env().game
    base.snake = Snake(cells, Direction.RIGHT)
    base.food = food
    base.steps_since_food = 30
    base_obs = ExtendedStateEncoder().encode(base)

    rotated = _empty_env().game
    rotated.snake = Snake([rotate(c) for c in cells], direction)
    rotated.food = rotate(food)
    rotated.steps_since_food = 30
    rotated_obs = ExtendedStateEncoder().encode(rotated)

    # All egocentric extended features (everything except the heading one-hot
    # at indices 9..12) must match under rotation.
    keep = [i for i in range(27) if not (9 <= i <= 12)]
    assert np.allclose(base_obs[keep], rotated_obs[keep], atol=1e-6)


def test_extended_encoder_does_not_mutate_game_and_empty_food():
    game = _empty_env().game
    game.food = None
    before = (game.snake.cells(), game.snake.direction, game.food, game.score, game.steps)
    obs = ExtendedStateEncoder().encode(game)
    after = (game.snake.cells(), game.snake.direction, game.food, game.score, game.steps)
    assert before == after
    assert np.all(np.isfinite(obs))


# --------------------------------------------------------------------------- #
# Action masking helpers
# --------------------------------------------------------------------------- #
def test_legal_mask_uses_only_immediate_danger_flags():
    # Risky but legal (no immediate collision): all three dangerous flags false.
    obs = np.array([0.0, 0.0, 0.0, 0.1, 0.1, 0.1], dtype=np.float32)
    assert legal_action_mask_from_observation(obs).tolist() == [True, True, True]
    # Straight and left are immediately fatal, right is safe.
    obs = np.array([1.0, 0.0, 1.0, 0.0, 0.9, 0.0], dtype=np.float32)
    assert legal_action_mask_from_observation(obs).tolist() == [False, True, False]


def test_legal_mask_batched_and_validation():
    batch = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32
    )
    mask = legal_action_mask_from_observation(batch)
    assert mask.shape == (3, 3)
    assert mask.tolist() == [
        [False, True, True],
        [True, True, True],
        [False, False, False],
    ]
    with pytest.raises(ValueError):
        legal_action_mask_from_observation(np.array([1.0, 0.0], dtype=np.float32))


def test_select_masked_action_never_picks_dangerous_when_safe_exists():
    q = np.array([10.0, 2.0, 5.0])
    legal = np.array([False, True, True])
    action, effective = select_masked_action(q, legal)
    assert action == 2
    assert np.isneginf(effective[0])
    assert effective[1] == 2.0 and effective[2] == 5.0
    # Ties among legal actions pick the first legal one deterministically.
    q = np.array([9.0, 3.0, 3.0])
    action, _ = select_masked_action(q, np.array([True, True, True]))
    assert action == 0


def test_select_masked_action_all_actions_dangerous_falls_back_to_raw_argmax():
    q = np.array([-1.0, 4.0, 2.0])
    legal = np.array([False, False, False])
    action, effective = select_masked_action(q, legal)
    assert action == 1
    assert np.allclose(effective, q)
    # All dangerous but different raw preference.
    action, _ = select_masked_action(np.array([0.5, -1.0, 3.0]), legal)
    assert action == 2


def test_select_masked_action_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        select_masked_action(np.zeros(3), np.zeros(2, dtype=bool))


# --------------------------------------------------------------------------- #
# Agent masking behaviour
# --------------------------------------------------------------------------- #
def test_agent_masking_greedy_and_exploration_only_use_legal_actions():
    agent = DQNAgent(4, 3, _config(), device="cpu", seed=5, action_masking=True)
    agent.q_values = lambda state: np.array([10.0, 1.0, 2.0])  # type: ignore[method-assign]
    state = np.array([1.0, 0.0, 0.0, 3.0], dtype=np.float32)  # straight dangerous
    for _ in range(10):
        assert agent.select_action(state, greedy=True) == 2
        assert agent.select_action(state, epsilon=0.0) == 2
    # epsilon=1 samples only the two legal actions (RIGHT=1, LEFT=2).
    actions = {agent.select_action(state, epsilon=1.0) for _ in range(80)}
    assert actions <= {1, 2}
    assert actions == {1, 2}


def test_agent_masking_all_dangerous_falls_back_and_default_agent_is_unchanged():
    agent = DQNAgent(4, 3, _config(), device="cpu", seed=5, action_masking=True)
    agent.q_values = lambda state: np.array([1.0, 5.0, 2.0])  # type: ignore[method-assign]
    state = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    assert agent.select_action(state, greedy=True) == 1
    # Default agent (no masking) still takes the highest Q even when dangerous.
    plain = DQNAgent(4, 3, _config(), device="cpu", seed=5)
    plain.q_values = lambda state: np.array([10.0, 1.0, 2.0])  # type: ignore[method-assign]
    assert plain.select_action(state, greedy=True) == 0


def test_agent_masking_masks_next_state_targets():
    torch.manual_seed(0)
    agent = DQNAgent(4, 3, _config(gamma=0.95), device="cpu", seed=5, action_masking=True)
    state = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    # Next state: action 0 is immediately fatal, actions 1 and 2 are safe.
    next_state = np.array([1.0, 0.0, 0.0, 0.5], dtype=np.float32)
    with torch.no_grad():
        next_raw = agent.target_network(torch.as_tensor(next_state).unsqueeze(0))[0]
    safe_max = max(float(next_raw[1]), float(next_raw[2]))
    with torch.no_grad():
        predicted = float(agent.policy_network(torch.as_tensor(state).unsqueeze(0))[0, 1])
    expected_target = 1.0 + 0.95 * safe_max
    batch = ReplayBatch(
        states=np.asarray([state], dtype=np.float32),
        actions=np.asarray([1], dtype=np.int64),
        rewards=np.asarray([1.0], dtype=np.float32),
        next_states=np.asarray([next_state], dtype=np.float32),
        dones=np.asarray([0.0], dtype=np.float32),
    )
    loss = agent.learn(batch)
    assert loss == pytest.approx((predicted - expected_target) ** 2, rel=1e-4, abs=1e-5)
    assert safe_max > float(next_raw[0]) or float(next_raw[0]) <= safe_max  # sanity


def test_agent_masking_all_illegal_next_state_is_finite():
    agent = DQNAgent(4, 3, _config(), device="cpu", seed=5, action_masking=True)
    state = np.zeros(4, dtype=np.float32)
    next_state = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    batch = ReplayBatch(
        states=np.asarray([state], dtype=np.float32),
        actions=np.asarray([0], dtype=np.int64),
        rewards=np.asarray([-10.0], dtype=np.float32),
        next_states=np.asarray([next_state], dtype=np.float32),
        dones=np.asarray([0.0], dtype=np.float32),
    )
    loss = agent.learn(batch)
    assert np.isfinite(loss)


def test_payload_action_masking_metadata_roundtrip():
    config = _config()
    agent = DQNAgent(18, 3, config, device="cpu", seed=5, action_masking=True)
    payload = {
        "format_version": 1,
        "model_version": "1.0",
        "architecture": {"state_dim": 18, "action_dim": 3, "hidden_layers": 1, "neurons": 8},
        "state_dict": agent.policy_network.state_dict(),
        "trained_episodes": 1,
        "saved_at": "2026-01-01T00:00:00+00:00",
        "action_masking": True,
        "encoder": "legacy",
    }
    restored = DQNAgent.from_model_payload(payload, config, device="cpu")
    assert restored.action_masking is True
    # Old payload without the key keeps masking disabled.
    legacy_payload = {k: v for k, v in payload.items() if k not in ("action_masking", "encoder")}
    legacy = DQNAgent.from_model_payload(legacy_payload, config, device="cpu")
    assert legacy.action_masking is False


def test_extended_network_rejects_legacy_weights():
    config = _config()
    agent = DQNAgent(27, 3, config, device="cpu", seed=5)
    payload = {
        "architecture": {"state_dim": 27, "action_dim": 3, "hidden_layers": 1, "neurons": 8},
        "state_dict": agent.policy_network.state_dict(),
    }
    wrong = {
        "architecture": {"state_dim": 18, "action_dim": 3, "hidden_layers": 1, "neurons": 8},
        "state_dict": agent.policy_network.state_dict(),
    }
    with pytest.raises(Exception, match="do not match"):
        DQNAgent.from_model_payload(wrong, config, device="cpu")
    loaded = DQNAgent.from_model_payload(payload, config, device="cpu")
    assert loaded.architecture["state_dim"] == 27


# --------------------------------------------------------------------------- #
# Trap-penalty experimental reward wrapper
# --------------------------------------------------------------------------- #
def test_trap_penalty_environment_penalizes_entering_closed_pocket():
    from custom_env import TrapPenaltyEnvironment

    with pytest.raises(ValueError):
        TrapPenaltyEnvironment(trap_penalty=-1.0, seed=7)
    env = TrapPenaltyEnvironment(
        trap_penalty=0.5,
        reward_config=RewardConfig(step_penalty=0.0, distance_reward=0.0, repeat_penalty=0.0),
        max_steps_without_food=120,
        seed=7,
    )
    env.game.food = (0, 9)
    # Simulate a transition from open space (space>=length) to closed pocket.
    calls = {"n": 0}

    def fake_space():
        calls["n"] += 1
        return (20, 10) if calls["n"] == 1 else (5, 10)

    env._space_and_length = fake_space  # type: ignore[method-assign]
    out = env.step(Action.STRAIGHT)
    assert out.info["trap_entered"] is True
    assert out.reward == pytest.approx(-0.5)
    # Already trapped: another move gets no second penalty.
    out2 = env.step(Action.STRAIGHT)
    assert out2.info["trap_entered"] is False
    assert out2.reward == pytest.approx(0.0)


def test_trap_penalty_environment_no_penalty_when_staying_open():
    from custom_env import TrapPenaltyEnvironment

    env = TrapPenaltyEnvironment(
        trap_penalty=0.5,
        reward_config=RewardConfig(step_penalty=0.0, distance_reward=0.0, repeat_penalty=0.0),
        max_steps_without_food=120,
        seed=7,
    )
    out = env.step(Action.STRAIGHT)
    assert out.info["trap_entered"] is False
    assert out.reward == pytest.approx(0.0)
