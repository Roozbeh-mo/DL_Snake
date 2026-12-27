"""Pure-Python Snake rules engine (no pygame, no RL dependencies)."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, List, Optional, Set

from .food import FoodSpawner
from .snake import (
    OPPOSITE,
    VECTORS,
    Action,
    Direction,
    Position,
    Snake,
    rotate_direction,
)
from config import GameConfig


class CollisionType(Enum):
    NONE = "none"
    WALL = "wall"
    BODY = "body"


class GameOverError(RuntimeError):
    """Raised when ``step`` is called after the episode has ended."""


@dataclass(frozen=True)
class StepResult:
    """Outcome of one engine tick."""

    moved: bool
    ate_food: bool
    collision: CollisionType
    won: bool
    revisited: bool = False


class SnakeGame:
    """Deterministic-by-seed implementation of the classic Snake rules.

    Rules
    -----
    * The snake lives on a ``width x height`` grid and starts with length 3.
    * Exactly one apple is on the board at any time.
    * Eating an apple grows the snake by one segment and adds one point.
    * Hitting a wall or the snake's own body ends the game.
    * Moving into the cell that the tail is vacating on the same tick is legal.
    * Filling the whole board is a win.
    * Only relative actions (straight / right / left) exist for the agent, so a
      180-degree reversal can never be produced.  Human input is queued through
      :meth:`queue_turn`, which rejects reversals.
    """

    def __init__(self, config: Optional[GameConfig] = None, seed: Optional[int] = None):
        self.config = config or GameConfig()
        self.config.validate()
        self.width = self.config.width
        self.height = self.config.height
        self.rng = random.Random(seed)
        self._spawner = FoodSpawner(self.rng)
        self.snake = Snake([(0, 0)], Direction.RIGHT)
        self.food: Optional[Position] = None
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.game_over = False
        self.won = False
        self.collision = CollisionType.NONE
        self.visited_since_food: Set[Position] = set()
        self._turn_queue: Deque[Direction] = deque()
        self.reset()

    # ------------------------------------------------------------------ #
    # Episode lifecycle
    # ------------------------------------------------------------------ #
    def reset(self, seed: Optional[int] = None) -> None:
        """Start a new episode.  Passing *seed* reseeds the food RNG."""
        if seed is not None:
            self.rng.seed(seed)
        head_x = self.width // 2
        center_y = self.height // 2
        body = [(head_x - i, center_y) for i in range(3)]
        self.snake = Snake(body, Direction.RIGHT)
        self.food = self._spawner.spawn(self.width, self.height, set(body))
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.game_over = self.food is None
        self.won = self.food is None
        self.collision = CollisionType.NONE
        self.visited_since_food = {self.snake.head}
        self._turn_queue.clear()

    @property
    def alive(self) -> bool:
        return not self.game_over

    # ------------------------------------------------------------------ #
    # Human input queue (absolute directions)
    # ------------------------------------------------------------------ #
    def queue_turn(self, direction: Direction) -> bool:
        """Queue an absolute direction for the next tick(s).

        Returns ``True`` when the turn was accepted.  Reversals, duplicates and
        a third queued turn are rejected.
        """
        if self.game_over:
            return False
        try:
            direction = Direction(direction)
        except ValueError:
            return False
        reference = self._turn_queue[-1] if self._turn_queue else self.snake.direction
        if direction == reference or direction == OPPOSITE[reference]:
            return False
        if len(self._turn_queue) >= 2:
            return False
        self._turn_queue.append(direction)
        return True

    # ------------------------------------------------------------------ #
    # Simulation
    # ------------------------------------------------------------------ #
    def step(self, action: Optional[Action | int] = None) -> StepResult:
        """Advance the game by one tick.

        ``action`` is a relative :class:`Action`.  ``None`` uses the next queued
        human turn (or keeps going straight when the queue is empty).
        """
        if self.game_over:
            raise GameOverError("The episode is over; call reset() before stepping again")

        if action is None:
            new_direction = self._turn_queue.popleft() if self._turn_queue else self.snake.direction
        else:
            act = Action(action)
            new_direction = rotate_direction(self.snake.direction, act)

        if new_direction == OPPOSITE[self.snake.direction]:
            raise ValueError("180-degree turns are not allowed")

        self.steps += 1
        head = self.snake.head
        vx, vy = VECTORS[int(new_direction)]
        next_head: Position = (head[0] + vx, head[1] + vy)

        # Wall collision
        if not (0 <= next_head[0] < self.width and 0 <= next_head[1] < self.height):
            return self._die(CollisionType.WALL)

        eating = next_head == self.food
        body: List[Position] = list(self.snake.body)
        # If the snake is not eating, the tail vacates its cell this tick.
        remaining_body = body if eating else body[:-1]
        if next_head in remaining_body:
            return self._die(CollisionType.BODY)

        revisited = (not eating) and next_head in self.visited_since_food
        self.snake.direction = new_direction
        self.snake.body.appendleft(next_head)

        if eating:
            assert self.food is not None
            self.score += 1
            self.steps_since_food = 0
            self.visited_since_food = {next_head}
            if self.snake.length >= self.width * self.height:
                self.food = None
                self.won = True
                self.game_over = True
                self.collision = CollisionType.NONE
                self._turn_queue.clear()
                return StepResult(moved=True, ate_food=True, collision=CollisionType.NONE, won=True)
            self.food = self._spawner.spawn(self.width, self.height, set(self.snake.body))
            if self.food is None:  # defensive: board full but length check missed
                self.won = True
                self.game_over = True
                self._turn_queue.clear()
                return StepResult(moved=True, ate_food=True, collision=CollisionType.NONE, won=True)
        else:
            self.snake.body.pop()
            self.steps_since_food += 1
            self.visited_since_food.add(next_head)

        return StepResult(
            moved=True,
            ate_food=eating,
            collision=CollisionType.NONE,
            won=False,
            revisited=revisited,
        )

    def _die(self, collision: CollisionType) -> StepResult:
        self.collision = collision
        self.game_over = True
        self.won = False
        self._turn_queue.clear()
        return StepResult(moved=False, ate_food=False, collision=collision, won=False, revisited=False)

    # ------------------------------------------------------------------ #
    # Debug helpers
    # ------------------------------------------------------------------ #
    def render_ascii(self) -> str:
        """Return a compact ASCII snapshot (useful in tests and notebooks)."""
        rows = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                if (x, y) == self.snake.head:
                    row.append("H")
                elif (x, y) in self.snake.body:
                    row.append("o")
                elif (x, y) == self.food:
                    row.append("*")
                else:
                    row.append(".")
            rows.append("".join(row))
        return "\n".join(rows)
