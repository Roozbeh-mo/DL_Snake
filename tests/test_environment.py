"""Tests for the RL environment (reward shaping) and egocentric state encoder."""

from __future__ import annotations

import numpy as np
import pytest

from ai.state_encoder import STATE_DIM, StateEncoder
from config import GameConfig, RewardConfig, Settings
from game.environment import SnakeEnvironment
from game.snake import Action, Direction, Snake


def _env(**overrides) -> SnakeEnvironment:
    """Environment with shaping disabled unless overridden (isolates each reward term)."""
    values = dict(
        food_reward=10.0,
        death_penalty=10.0,
        step_penalty=0.0,
        distance_reward=0.0,
        repeat_penalty=0.0,
        truncation_penalty=0.0,
        win_reward=0.0,
    )
    values.update(overrides)
    return SnakeEnvironment(
        reward_config=RewardConfig(**values),
        max_steps_without_food=120,
        seed=7,
    )


# --------------------------------------------------------------------------- #
# Observation / state encoder
# --------------------------------------------------------------------------- #
def test_observation_shape_dtype_and_range():
    env = SnakeEnvironment(seed=7)
    observation = env.reset()
    assert observation.shape == (STATE_DIM,) == (18,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))
    assert env.state_dim == 18
    assert env.observation().shape == (18,)


def test_initial_state_features():
    env = SnakeEnvironment(seed=7)
    obs = env.observation()
    encoder = StateEncoder()
    named = encoder.describe(obs)
    assert list(named.keys()) == list(encoder.feature_names)
    assert named["danger_straight"] == 0.0
    assert named["danger_right"] == 0.0
    assert named["danger_left"] == 0.0
    assert named["dir_right"] == 1.0
    assert named["dir_down"] == named["dir_left"] == named["dir_up"] == 0.0
    assert named["length"] == pytest.approx(3 / 100)
    # Board is empty apart from the snake, so every flood fill reaches 98 cells.
    assert named["space_now"] == pytest.approx(0.98)
    assert named["space_straight"] == pytest.approx(0.98)
    assert named["space_right"] == pytest.approx(0.98)
    assert named["space_left"] == pytest.approx(0.98)


def test_danger_and_clear_distance_features_in_egocentric_frame():
    game = SnakeEnvironment(seed=7).game
    # Head in the top-right corner facing RIGHT: wall straight, free below/above.
    game.snake = Snake([(9, 5), (8, 5), (7, 5)], Direction.RIGHT)
    game.food = None
    obs = StateEncoder().encode(game)
    assert obs[0] == 1.0 and obs[1] == 0.0 and obs[2] == 0.0  # danger straight/right/left
    assert obs[3] == pytest.approx(0.1)  # wall straight ahead, 1 cell
    assert obs[4] == pytest.approx(0.5)  # right (down): (9,6)..(9,9) reachable, wall at distance 5
    assert obs[5] == pytest.approx(0.6)  # left (up): (9,4)..(9,0) reachable, wall at distance 6
    assert list(obs[6:9]) == [0.0, 0.0, 0.0]  # no apple on the board
    assert list(obs[9:13]) == [1.0, 0.0, 0.0, 0.0]
    assert obs[13] == 0.0  # moving straight hits the wall -> no reachable space
    assert obs[14] == pytest.approx(0.98)
    assert obs[15] == pytest.approx(0.98)
    assert obs[16] == pytest.approx(0.98)
    assert obs[17] == pytest.approx(3 / 100)


def test_danger_detects_own_body():
    game = SnakeEnvironment(seed=7).game
    game.snake = Snake([(5, 5), (6, 5), (6, 6), (5, 6), (5, 7), (4, 7)], Direction.LEFT)
    game.food = None
    obs = StateEncoder().encode(game)
    # Heading LEFT: straight (4,5)..(0,5) -> blocked at distance 6; right = UP
    # (5,4)..(5,0) -> also 6; left = DOWN (5,6) is a non-tail body segment -> danger.
    assert obs[0] == 0.0 and obs[1] == 0.0 and obs[2] == 1.0
    assert obs[3] == pytest.approx(0.6)
    assert obs[4] == pytest.approx(0.6)
    assert obs[5] == pytest.approx(0.1)
    # Flood fill after turning into the body is zero, the other two are positive.
    assert obs[13] > 0.0 and obs[14] > 0.0 and obs[15] == 0.0


def test_food_features_are_egocentric():
    game = SnakeEnvironment(seed=7).game
    game.food = (7, 3)  # 2 cells ahead, 2 cells "above" the right-hand side
    obs = StateEncoder().encode(game)
    scale = 9.0
    assert obs[6] == pytest.approx(2 / scale)  # forward
    assert obs[7] == pytest.approx(-2 / scale)  # right vector is DOWN -> above is negative
    assert obs[8] == pytest.approx(np.hypot(2, 2) / np.hypot(9, 9))


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_observation_is_rotation_invariant(turns):
    size = 10

    def rotate(cell):
        x, y = cell
        for _ in range(turns):
            x, y = size - 1 - y, x
        return (x, y)

    cells = [(5, 5), (4, 5), (3, 5)]
    food = (7, 3)
    direction = Direction((int(Direction.RIGHT) + turns) % 4)

    base = SnakeEnvironment(seed=7).game
    base.snake = Snake(cells, Direction.RIGHT)
    base.food = food
    base_obs = StateEncoder().encode(base)

    rotated = SnakeEnvironment(seed=7).game
    rotated.snake = Snake([rotate(cell) for cell in cells], direction)
    rotated.food = rotate(food)
    rotated_obs = StateEncoder().encode(rotated)

    shared = np.r_[base_obs[:9], base_obs[13:]]
    rotated_shared = np.r_[rotated_obs[:9], rotated_obs[13:]]
    assert np.allclose(shared, rotated_shared, atol=1e-6), "egocentric features must not depend on board orientation"
    # The heading one-hot must move with the rotation.
    assert rotated_obs[9 + int(direction)] == 1.0
    assert sum(rotated_obs[9:13]) == 1.0


def test_encoder_does_not_mutate_game():
    game = SnakeEnvironment(seed=7).game
    game.food = (7, 3)
    before = (game.snake.cells(), game.snake.direction, game.food, game.score, game.steps)
    StateEncoder().encode(game)
    after = (game.snake.cells(), game.snake.direction, game.food, game.score, game.steps)
    assert before == after


# --------------------------------------------------------------------------- #
# Reward shaping
# --------------------------------------------------------------------------- #
def test_closer_move_reward():
    env = SnakeEnvironment(seed=7)  # defaults: step_penalty=0.01, distance_reward=0.2
    # Apple two cells ahead: moving closer reduces Manhattan distance 2 -> 1.
    env.game.food = (7, 5)
    out = env.step(Action.STRAIGHT)
    assert out.reward == pytest.approx(-0.01 + 0.2)
    assert not out.terminated and not out.truncated
    assert out.info["score"] == 0 and out.info["steps_since_food"] == 1
    assert out.observation.shape == (18,)


def test_farther_move_reward():
    env = SnakeEnvironment(seed=7)
    # Apple at (5,3): distance from (5,5) is 2; moving right makes it 3.
    env.game.food = (5, 3)
    out = env.step(Action.STRAIGHT)
    assert out.reward == pytest.approx(-0.01 - 0.2)
    assert not out.terminated and not out.truncated


def test_eating_apple_reward_replaces_step_shaping():
    env = SnakeEnvironment(seed=7)
    env.game.food = (6, 5)
    out = env.step(Action.STRAIGHT)
    assert out.reward == pytest.approx(10.0)
    assert out.info["ate_food"] is True and out.info["score"] == 1
    assert out.info["steps_since_food"] == 0
    assert not out.terminated and not out.truncated
    assert env.game.snake.length == 4
    # A new apple spawned somewhere free and the observation reflects the new state.
    assert env.game.food not in env.game.snake.cells()
    assert out.observation.shape == (18,)


def test_repeat_cell_penalty_only_on_revisit():
    env = _env(repeat_penalty=0.1)
    env.game.food = (0, 9)
    # RIGHT -> UP -> LEFT -> DOWN -> RIGHT: the last move re-enters (5,5).
    actions = [Action.LEFT, Action.LEFT, Action.LEFT, Action.LEFT]
    outputs = [env.step(action) for action in actions]
    assert [o.info["revisited"] for o in outputs] == [False, False, False, True]
    assert [o.reward for o in outputs] == pytest.approx([0.0, 0.0, 0.0, -0.1])


def test_normal_move_combines_step_distance_and_repeat_terms():
    reward = RewardConfig(
        food_reward=3.5,
        death_penalty=7.25,
        step_penalty=0.02,
        distance_reward=0.3,
        repeat_penalty=0.25,
        truncation_penalty=4.0,
        win_reward=20.0,
    )
    env = SnakeEnvironment(reward_config=reward, max_steps_without_food=120, seed=7)
    env.game.food = (7, 5)
    out = env.step(Action.STRAIGHT)
    assert out.reward == pytest.approx(-0.02 + 0.3)
    out = env.step(Action.STRAIGHT)  # (6,5) -> (7,5), eats the apple
    assert out.reward == pytest.approx(3.5)
    assert out.info["score"] == 1 and out.info["ate_food"] is True


def test_wall_collision_penalty_is_exact_and_terminal():
    env = SnakeEnvironment(seed=7)
    env.game.food = (0, 0)
    for _ in range(4):
        out = env.step(Action.STRAIGHT)
        assert not out.terminated and not out.truncated
    out = env.step(Action.STRAIGHT)
    assert out.reward == pytest.approx(-10.0)  # death penalty only, no step shaping on death
    assert out.terminated is True and out.truncated is False
    assert out.info["collision"] == "wall" and out.info["won"] is False
    assert env.done
    assert env.game.collision.value == "wall"
    with pytest.raises(RuntimeError):
        env.step(Action.STRAIGHT)


def test_self_collision_penalty_is_terminal():
    env = SnakeEnvironment(seed=7)
    env.game.food = (0, 0)
    env.game.snake = Snake([(5, 5), (4, 5), (4, 6), (5, 6), (6, 6)], Direction.RIGHT)
    out = env.step(Action.RIGHT)  # turns DOWN into its own body
    assert out.reward == pytest.approx(-10.0)
    assert out.terminated is True and out.truncated is False
    assert out.info["collision"] == "body"
    assert env.done


def test_custom_death_penalty_value():
    env = _env(death_penalty=7.25)
    env.game.food = (0, 0)
    env.game.snake = Snake([(9, 5), (8, 5), (7, 5)], Direction.RIGHT)
    out = env.step(Action.STRAIGHT)
    assert out.reward == pytest.approx(-7.25)
    assert out.terminated is True


def test_truncation_when_no_food_for_too_long():
    env = _env(truncation_penalty=5.0)
    env.max_steps_without_food = 3
    env.game.food = (0, 0)
    outputs = [env.step(Action.STRAIGHT) for _ in range(3)]
    assert [o.truncated for o in outputs] == [False, False, True]
    assert [o.terminated for o in outputs] == [False, False, False]
    assert outputs[0].reward == pytest.approx(0.0)
    assert outputs[2].reward == pytest.approx(-5.0)
    assert outputs[2].info["steps_since_food"] == 3
    assert not env.game.game_over and env.game.alive  # engine episode still alive, env ended it
    assert env.done
    with pytest.raises(RuntimeError):
        env.step(Action.STRAIGHT)


def test_eating_resets_truncation_counter():
    env = _env()
    env.max_steps_without_food = 3
    env.game.food = (7, 5)  # two cells ahead
    first = env.step(Action.STRAIGHT)
    assert first.info["steps_since_food"] == 1 and not first.truncated
    second = env.step(Action.STRAIGHT)
    assert second.info["ate_food"] is True
    assert second.info["steps_since_food"] == 0
    assert not second.truncated and not second.terminated
    third = env.step(Action.STRAIGHT)
    assert third.info["steps_since_food"] == 1 and not third.truncated


def test_win_reward_added_to_food_reward():
    game_config = GameConfig(width=4, height=4)
    reward = RewardConfig(
        food_reward=10.0,
        death_penalty=10.0,
        step_penalty=0.01,
        distance_reward=0.2,
        repeat_penalty=0.1,
        truncation_penalty=5.0,
        win_reward=50.0,
    )
    env = SnakeEnvironment(game_config=game_config, reward_config=reward, max_steps_without_food=120, seed=1)
    body = [
        (2, 3), (1, 3), (0, 3), (0, 2), (0, 1), (0, 0), (1, 0), (2, 0),
        (3, 0), (3, 1), (3, 2), (2, 2), (1, 2), (1, 1), (2, 1),
    ]
    env.game.snake = Snake(body, Direction.RIGHT)
    env.game.food = (3, 3)
    env.game.score = 15
    env.game.visited_since_food = set(body)
    out = env.step(Action.STRAIGHT)
    assert out.info["won"] is True and out.info["ate_food"] is True
    assert out.info["score"] == 16
    assert out.reward == pytest.approx(10.0 + 50.0)
    assert out.terminated is True and out.truncated is False
    assert env.game.won and env.done


def test_reset_revives_environment_after_episode_end():
    env = _env(truncation_penalty=5.0)
    env.max_steps_without_food = 2
    env.game.food = (0, 0)
    env.step(Action.STRAIGHT)
    env.step(Action.STRAIGHT)
    assert env.done
    observation = env.reset(seed=7)
    assert not env.done
    assert observation.shape == (18,)
    assert env.game.steps == 0 and env.game.score == 0 and env.game.snake.length == 3
    out = env.step(Action.STRAIGHT)
    assert out.info["steps"] == 1


# --------------------------------------------------------------------------- #
# Construction helpers
# --------------------------------------------------------------------------- #
def test_from_settings_uses_training_and_reward_config():
    settings = Settings()
    settings.training.max_steps_without_food = 77
    settings.reward.food_reward = 4.5
    env = SnakeEnvironment.from_settings(settings, seed=11)
    assert env.max_steps_without_food == 77
    assert env.reward_config == settings.reward
    assert env.state_dim == 800
    assert env.game.width == 10 and env.game.height == 10


def test_invalid_max_steps_rejected():
    with pytest.raises(ValueError):
        SnakeEnvironment(max_steps_without_food=0)
