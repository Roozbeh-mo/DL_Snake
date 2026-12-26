"""Tests for the pure-Python Snake engine (``game/engine.py``)."""

from __future__ import annotations

import random

import pytest

from config import GameConfig
from game.engine import CollisionType, GameOverError, SnakeGame
from game.food import FoodSpawner
from game.snake import (
    ACTION_COUNT,
    OPPOSITE,
    VECTORS,
    Action,
    Direction,
    Snake,
    direction_from_key,
    rotate_direction,
)


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
def test_three_relative_actions_only():
    assert ACTION_COUNT == 3
    assert [int(a) for a in Action] == [0, 1, 2]
    assert {a.name for a in Action} == {"STRAIGHT", "RIGHT", "LEFT"}


@pytest.mark.parametrize("direction", list(Direction))
def test_actions_never_reverse(direction):
    for action in Action:
        new_direction = rotate_direction(direction, action)
        assert new_direction != OPPOSITE[direction], "180-degree turn must be impossible"
        if action == Action.STRAIGHT:
            assert new_direction == direction


def test_rotate_direction_right_and_left():
    assert rotate_direction(Direction.RIGHT, Action.RIGHT) == Direction.DOWN
    assert rotate_direction(Direction.DOWN, Action.RIGHT) == Direction.LEFT
    assert rotate_direction(Direction.UP, Action.LEFT) == Direction.LEFT
    assert rotate_direction(Direction.UP, Action.RIGHT) == Direction.RIGHT
    assert rotate_direction(Direction.LEFT, Action.LEFT) == Direction.DOWN


def test_vectors_are_consistent():
    # Directions are clockwise: RIGHT -> DOWN -> LEFT -> UP (screen coordinates).
    assert VECTORS[Direction.RIGHT] == (1, 0)
    assert VECTORS[Direction.DOWN] == (0, 1)
    assert VECTORS[Direction.LEFT] == (-1, 0)
    assert VECTORS[Direction.UP] == (0, -1)


def test_direction_from_key():
    assert direction_from_key("up") == Direction.UP
    assert direction_from_key("LEFT") == Direction.LEFT
    assert direction_from_key((0, 1)) == Direction.DOWN
    assert direction_from_key("nope") is None
    assert direction_from_key((1, 1)) is None
    assert direction_from_key(42) is None  # type: ignore[arg-type]


def test_snake_requires_a_body():
    with pytest.raises(ValueError):
        Snake([])
    snake = Snake([(1, 1), (0, 1)], Direction.LEFT)
    assert snake.head == (1, 1)
    assert snake.tail == (0, 1)
    assert snake.length == 2
    assert snake.occupies((0, 1)) and not snake.occupies((5, 5))


# --------------------------------------------------------------------------- #
# Reset / board
# --------------------------------------------------------------------------- #
def test_board_is_10x10_and_initial_state():
    game = SnakeGame(seed=3)
    assert (game.width, game.height) == (10, 10)
    assert game.score == 0 and game.steps == 0
    assert game.snake.length == 3
    assert game.snake.direction == Direction.RIGHT
    assert game.snake.head == (5, 5)
    assert game.snake.cells() == [(5, 5), (4, 5), (3, 5)]
    assert game.food is not None
    assert game.food not in game.snake.cells()
    assert 0 <= game.food[0] < 10 and 0 <= game.food[1] < 10
    assert not game.game_over and game.alive


def test_food_spawner_returns_none_on_full_board():
    spawner = FoodSpawner(random.Random(1))
    blocked = {(x, y) for x in range(4) for y in range(4)}
    assert spawner.spawn(4, 4, blocked) is None
    blocked.remove((2, 3))
    assert spawner.spawn(4, 4, blocked) == (2, 3)


def test_reset_reseeds_and_restores_state():
    game = SnakeGame(seed=123)
    first_food = game.food
    for _ in range(3):
        game.step(Action.STRAIGHT)
    assert game.steps == 3
    game.reset(seed=123)
    assert game.food == first_food
    assert game.steps == 0 and game.score == 0
    assert game.snake.length == 3 and game.snake.direction == Direction.RIGHT
    assert not game.game_over


# --------------------------------------------------------------------------- #
# Movement and actions
# --------------------------------------------------------------------------- #
def test_relative_actions_move_the_head_correctly():
    game = SnakeGame(seed=1)
    game.food = (0, 0)  # far away from the action
    game.step(Action.STRAIGHT)
    assert game.snake.head == (6, 5)
    assert game.snake.direction == Direction.RIGHT
    game.step(Action.RIGHT)  # RIGHT -> DOWN
    assert game.snake.head == (6, 6)
    assert game.snake.direction == Direction.DOWN
    game.step(Action.LEFT)  # DOWN -> RIGHT
    assert game.snake.head == (7, 6)
    assert game.snake.direction == Direction.RIGHT
    assert len(game.snake.cells()) == 3  # length only grows on apples


def test_eating_apple_grows_by_one_and_scores():
    game = SnakeGame(seed=1)
    game.food = (6, 5)  # directly ahead
    assert game.snake.length == 3
    result = game.step(Action.STRAIGHT)
    assert result.moved and result.ate_food and not result.won
    assert result.collision == CollisionType.NONE
    assert game.score == 1
    assert game.snake.length == 4
    assert game.snake.head == (6, 5)
    assert game.steps_since_food == 0
    assert game.food is not None and game.food not in game.snake.cells()
    assert game.visited_since_food == {(6, 5)}


def test_apple_increases_steps_since_food_otherwise():
    game = SnakeGame(seed=1)
    game.food = (9, 0)
    game.step(Action.STRAIGHT)
    game.step(Action.STRAIGHT)
    assert game.steps_since_food == 2


def test_step_without_action_uses_queued_turn_or_straight():
    game = SnakeGame(seed=1)
    game.food = (0, 0)
    assert game.queue_turn(Direction.UP) is True
    game.step(None)
    assert game.snake.head == (5, 4) and game.snake.direction == Direction.UP
    game.step(None)  # queue empty -> continue straight
    assert game.snake.head == (5, 3) and game.snake.direction == Direction.UP


# --------------------------------------------------------------------------- #
# Collisions
# --------------------------------------------------------------------------- #
def test_wall_collision_ends_the_game():
    game = SnakeGame(seed=1)
    game.food = (0, 0)
    for _ in range(4):
        game.step(Action.STRAIGHT)
        assert game.alive
    assert game.snake.head == (9, 5)
    result = game.step(Action.STRAIGHT)
    assert result.collision == CollisionType.WALL
    assert not result.moved and not result.won
    assert game.game_over and not game.won
    assert game.collision == CollisionType.WALL
    assert game.steps == 5  # the fatal tick counted
    with pytest.raises(GameOverError):
        game.step(Action.STRAIGHT)


def test_wall_collision_at_every_border():
    for start, direction in (
        ((5, 0), Direction.UP),
        ((5, 9), Direction.DOWN),
        ((0, 5), Direction.LEFT),
        ((9, 5), Direction.RIGHT),
    ):
        game = SnakeGame(seed=1)
        dx, dy = VECTORS[direction]
        cells = [start, (start[0] - dx, start[1] - dy), (start[0] - 2 * dx, start[1] - 2 * dy)]
        assert all(0 <= x < 10 and 0 <= y < 10 for x, y in cells)
        game.snake = Snake(cells, direction)
        game.food = next((x, y) for y in range(10) for x in range(10) if (x, y) not in cells)
        result = game.step(Action.STRAIGHT)
        assert result.collision == CollisionType.WALL
        assert game.game_over and not game.won


def test_self_collision_ends_the_game():
    game = SnakeGame(seed=1)
    game.food = (0, 0)
    # Head (5,5), heading RIGHT; turning RIGHT -> DOWN -> (5,6) is part of the body.
    game.snake = Snake([(5, 5), (4, 5), (4, 6), (5, 6), (6, 6)], Direction.RIGHT)
    result = game.step(Action.RIGHT)
    assert result.collision == CollisionType.BODY
    assert not result.moved
    assert game.game_over and game.collision == CollisionType.BODY
    assert game.score == 0
    with pytest.raises(GameOverError):
        game.step(Action.STRAIGHT)


def test_moving_into_tail_cell_is_legal():
    game = SnakeGame(seed=1)
    game.food = (0, 0)
    # Tail (5,6) is the cell directly below the head; moving DOWN enters it as it vacates.
    game.snake = Snake([(5, 5), (4, 5), (4, 6), (5, 6)], Direction.RIGHT)
    game.queue_turn(Direction.DOWN)
    result = game.step(None)
    assert result.moved and result.collision == CollisionType.NONE
    assert not game.game_over
    assert game.snake.head == (5, 6)
    assert game.snake.cells() == [(5, 6), (5, 5), (4, 5), (4, 6)]


def test_growing_into_tail_cell_when_eating_is_a_collision():
    # When the apple sits on the tail cell the tail does not vacate, so the move is fatal.
    game = SnakeGame(seed=1)
    game.snake = Snake([(5, 5), (4, 5), (4, 6), (5, 6)], Direction.RIGHT)
    game.food = (5, 6)
    game.queue_turn(Direction.DOWN)
    result = game.step(None)
    assert result.collision == CollisionType.BODY
    assert game.game_over


def test_direct_reversal_is_rejected_by_engine():
    game = SnakeGame(seed=1)
    assert not game.queue_turn(Direction.LEFT)  # 180 degrees from the heading
    assert game.snake.direction == Direction.RIGHT
    # Force an opposite direction into the queue bypassing queue_turn: the
    # engine itself must still refuse to execute a 180-degree reversal.
    game._turn_queue.append(Direction.LEFT)  # noqa: SLF001
    with pytest.raises(ValueError):
        game.step(None)


# --------------------------------------------------------------------------- #
# Human input queue
# --------------------------------------------------------------------------- #
def test_queue_turn_rules():
    game = SnakeGame(seed=1)
    assert not game.queue_turn(Direction.RIGHT)  # same as heading
    assert not game.queue_turn(Direction.LEFT)  # 180 degrees from heading
    assert game.queue_turn(Direction.UP)
    assert not game.queue_turn(Direction.UP)  # duplicate of last queued
    assert not game.queue_turn(Direction.DOWN)  # 180 degrees from last queued
    assert game.queue_turn(Direction.LEFT)  # second queued turn allowed
    assert not game.queue_turn(Direction.DOWN)  # third turn rejected (queue is full)
    assert not game.queue_turn(99)  # type: ignore[arg-type]
    game.step(None)
    assert game.snake.direction == Direction.UP
    game.step(None)
    assert game.snake.direction == Direction.LEFT
    game.step(None)
    assert game.snake.direction == Direction.LEFT  # queue empty -> straight

    game.game_over = True
    assert not game.queue_turn(Direction.DOWN)


def test_revisited_flag_detects_loops():
    game = SnakeGame(seed=1)
    game.food = (0, 9)
    # RIGHT -> UP -> LEFT -> DOWN -> RIGHT returns to the starting cell (5,5).
    path = [Direction.UP, Direction.LEFT, Direction.DOWN, Direction.RIGHT]
    results = []
    for turn in path:
        assert game.queue_turn(turn)
        results.append(game.step(None))
    assert [r.revisited for r in results] == [False, False, False, True]
    assert game.snake.head == (5, 5)
    assert all(not r.ate_food for r in results)


# --------------------------------------------------------------------------- #
# Winning
# --------------------------------------------------------------------------- #
def _almost_full_game() -> SnakeGame:
    game = SnakeGame(GameConfig(width=4, height=4), seed=1)
    # 15-cell Hamiltonian snake covering every cell except (3,3), head at (2,3).
    body = [
        (2, 3), (1, 3), (0, 3), (0, 2), (0, 1), (0, 0), (1, 0), (2, 0),
        (3, 0), (3, 1), (3, 2), (2, 2), (1, 2), (1, 1), (2, 1),
    ]
    game.snake = Snake(body, Direction.RIGHT)
    game.food = (3, 3)
    game.score = 15
    game.visited_since_food = set(body)
    return game


def test_filling_the_board_wins_the_game():
    game = _almost_full_game()
    assert game.snake.length == 15
    result = game.step(Action.STRAIGHT)
    assert result.ate_food and result.won
    assert result.collision == CollisionType.NONE
    assert game.won and game.game_over
    assert game.score == 16
    assert game.snake.length == 16
    assert game.food is None
    with pytest.raises(GameOverError):
        game.step(Action.STRAIGHT)


def test_render_ascii_shows_head_body_and_food():
    game = SnakeGame(seed=7)
    text = game.render_ascii()
    lines = text.splitlines()
    assert len(lines) == 10 and all(len(line) == 10 for line in lines)
    head_x, head_y = game.snake.head
    food_x, food_y = game.food
    assert lines[head_y][head_x] == "H"
    assert lines[food_y][food_x] == "*"
    body = game.snake.cells()[1:]
    assert sum(line.count("o") for line in lines) == len(body)
