"""Egocentric feature extraction: turns a SnakeGame into a fixed-size vector.

Feature layout (STATE_DIM = 18), all values roughly in [-1, 1]:

    0..2   immediate danger straight / right / left (1.0 = collision next step)
    3..5   free distance to the first obstacle straight / right / left,
           normalised by max(width, height)
    6      apple offset along the heading, normalised
    7      apple offset along the agent's right-hand side, normalised
    8      normalised Euclidean distance to the apple
    9..12  current heading one-hot (RIGHT, DOWN, LEFT, UP)
    13..15 reachable free cells after moving straight / right / left,
           normalised by the board area (flood fill)
    16     reachable free cells from the current head, normalised
    17     snake length, normalised by the board area

Because every directional feature is computed in the snake's own frame, the
network does not have to learn four separate versions of the same situation.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from game.engine import SnakeGame
from game.snake import VECTORS, Action, Direction, Position, rotate_direction

STATE_DIM = 18
EXTENDED_STATE_DIM = 27
# Reference budget used to normalise hunger pressure.  Matches the default
# max_steps_without_food in data/settings.json (120 steps).
HUNGER_REFERENCE_STEPS = 120.0


class StateEncoder:
    """Converts the full game state into the numeric observation of the agent."""

    state_dim: int = STATE_DIM

    feature_names: Tuple[str, ...] = (
        "danger_straight",
        "danger_right",
        "danger_left",
        "clear_distance_straight",
        "clear_distance_right",
        "clear_distance_left",
        "food_forward",
        "food_right",
        "food_distance",
        "dir_right",
        "dir_down",
        "dir_left",
        "dir_up",
        "space_straight",
        "space_right",
        "space_left",
        "space_now",
        "length",
    )

    # ------------------------------------------------------------------ #
    def encode(self, game: SnakeGame) -> np.ndarray:
        """Return the 18-dimensional observation for *game* as float32."""
        width, height = game.width, game.height
        cell_count = width * height
        body: List[Position] = game.snake.cells()
        head = body[0]
        direction = Direction(game.snake.direction)
        fwd_vec = VECTORS[int(direction)]
        right_vec = VECTORS[(int(direction) + 1) % 4]
        left_vec = VECTORS[(int(direction) + 3) % 4]

        # Cells that remain occupied after the next move (the tail vacates).
        blocking = set(body[:-1])

        features: List[float] = []

        # 0..2: immediate danger straight / right / left (1.0 = collision next step)
        # 3..5: cells until the first obstacle straight / right / left, normalised
        max_axis = float(max(width, height))
        dangers: List[float] = []
        distances: List[float] = []
        for vec in (fwd_vec, right_vec, left_vec):
            distance = _obstacle_distance(head, vec, width, height, blocking)
            dangers.append(1.0 if distance == 1 else 0.0)
            distances.append(distance / max_axis)
        features.extend(dangers)
        features.extend(distances)

        # 6..8: food position in the egocentric frame
        food = game.food
        if food is None:
            features.extend((0.0, 0.0, 0.0))
        else:
            dx = food[0] - head[0]
            dy = food[1] - head[1]
            scale = float(max(width - 1, height - 1, 1))
            forward = (dx * fwd_vec[0] + dy * fwd_vec[1]) / scale
            right = (dx * right_vec[0] + dy * right_vec[1]) / scale
            diagonal = math.hypot(width - 1, height - 1) or 1.0
            features.extend((forward, right, math.hypot(dx, dy) / diagonal))

        # 9..12: heading one-hot (RIGHT, DOWN, LEFT, UP)
        for index in range(4):
            features.append(1.0 if int(direction) == index else 0.0)

        # 13..15: flood-fill reachable space after each candidate move
        for action in (Action.STRAIGHT, Action.RIGHT, Action.LEFT):
            features.append(
                self._reachable_after_action(game, action, blocking) / cell_count
            )

        # 16: reachable free space from the current head
        features.append(_flood_count(head, set(body[1:]), width, height) / cell_count)

        # 17: normalised length
        features.append(len(body) / cell_count)

        observation = np.asarray(features, dtype=np.float32)
        return observation

    # ------------------------------------------------------------------ #
    def _reachable_after_action(
        self, game: SnakeGame, action: Action, blocking: set[Position]
    ) -> int:
        """Flood-fill size after hypothetically taking *action* (0 if it dies)."""
        width, height = game.width, game.height
        head = game.snake.head
        new_direction = rotate_direction(game.snake.direction, action)
        vx, vy = VECTORS[int(new_direction)]
        next_head = (head[0] + vx, head[1] + vy)
        if not (0 <= next_head[0] < width and 0 <= next_head[1] < height):
            return 0
        eating = next_head == game.food
        body = game.snake.cells()
        # If the move eats the apple the tail does not vacate; otherwise it does.
        remaining = set(body) if eating else blocking
        if next_head in remaining:
            return 0
        return _flood_count(next_head, remaining, width, height)

    # ------------------------------------------------------------------ #
    def describe(self, observation: np.ndarray) -> Dict[str, float]:
        """Map an observation back to human-readable, named features."""
        return {
            name: float(value)
            for name, value in zip(self.feature_names, observation)
        }


class ExtendedStateEncoder(StateEncoder):
    """Phase 3 experimental encoder with 27 features.

    The first 18 features are exactly the legacy encoder output, so a model
    trained with this encoder remains a strict superset of the old state.
    Extra features add limited body-structure information that the legacy
    encoder only exposed indirectly through flood-fill counts:

        18..20 body_clear_straight/right/left: cells until the first body
               segment along each direction (0 when no body lies on that ray)
        21     tail_distance: Manhattan distance to the tail, normalised
        22     free_4_neighbors: fraction of free 4-neighbours around the head
        23     free_8_neighbors: fraction of free 8-neighbours around the head
        24..25 body_centroid_forward/right: egocentric direction of the body
               mass (excluding the head), normalised
        26     hunger_pressure: min(1, steps_since_food / 120)
    """

    state_dim: int = EXTENDED_STATE_DIM
    feature_names: Tuple[str, ...] = StateEncoder.feature_names + (
        "body_clear_straight",
        "body_clear_right",
        "body_clear_left",
        "tail_distance",
        "free_4_neighbors",
        "free_8_neighbors",
        "body_centroid_forward",
        "body_centroid_right",
        "hunger_pressure",
    )

    def encode(self, game: SnakeGame) -> np.ndarray:
        base = super().encode(game)
        width, height = game.width, game.height
        body: List[Position] = game.snake.cells()
        head = body[0]
        direction = Direction(game.snake.direction)
        fwd_vec = VECTORS[int(direction)]
        right_vec = VECTORS[(int(direction) + 1) % 4]
        left_vec = VECTORS[(int(direction) + 3) % 4]
        max_axis = float(max(width, height))
        scale = float(max(width - 1, height - 1, 1))
        blocking = set(body[:-1])
        body_without_head = set(body[1:])

        def body_clear(vec: Position) -> float:
            x, y = head
            distance = 1
            while True:
                x += vec[0]
                y += vec[1]
                if not (0 <= x < width and 0 <= y < height):
                    return 0.0
                if (x, y) in body_without_head:
                    return distance / max_axis
                distance += 1

        extra: List[float] = [
            body_clear(fwd_vec),
            body_clear(right_vec),
            body_clear(left_vec),
        ]
        tail = body[-1]
        diagonal = math.hypot(width - 1, height - 1) or 1.0
        extra.append(
            (abs(tail[0] - head[0]) + abs(tail[1] - head[1])) / diagonal
        )

        free_4 = 0
        free_8 = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = head[0] + dx, head[1] + dy
                free = (
                    0 <= nx < width
                    and 0 <= ny < height
                    and (nx, ny) not in blocking
                )
                if abs(dx) + abs(dy) == 1:
                    free_4 += int(free)
                if free:
                    free_8 += 1
        extra.extend((free_4 / 4.0, free_8 / 8.0))

        if len(body) > 1:
            rest = body[1:]
            mean_dx = sum(cell[0] - head[0] for cell in rest) / len(rest)
            mean_dy = sum(cell[1] - head[1] for cell in rest) / len(rest)
            extra.append(
                (mean_dx * fwd_vec[0] + mean_dy * fwd_vec[1]) / scale
            )
            extra.append(
                (mean_dx * right_vec[0] + mean_dy * right_vec[1]) / scale
            )
        else:
            extra.extend((0.0, 0.0))
        extra.append(min(1.0, game.steps_since_food / HUNGER_REFERENCE_STEPS))

        return np.concatenate([base, np.asarray(extra, dtype=np.float32)])


# --------------------------------------------------------------------------- #
# Full-board grid encoder (CNN input)
# --------------------------------------------------------------------------- #
GRID_CHANNELS = 8
GRID_ENCODER_NAME = "grid"
ENCODER_CHOICES = ("features", "grid")

# Channel layout of the grid observation (shape: channels x height x width):
#   0  snake body cells (all segments, including head and tail)
#   1  snake head
#   2  food
#   3  heading RIGHT plane (all ones while heading RIGHT)
#   4  heading DOWN plane
#   5  heading LEFT plane
#   6  heading UP plane
#   7  snake tail


class GridStateEncoder:
    """Encode the whole board as a ``channels x height x width`` grid.

    The observation is returned flattened (channel-major, row-major) so it
    travels through the existing numpy replay buffer unchanged.  The CNN
    network reshapes it back to ``(channels, height, width)``.
    """

    name: str = GRID_ENCODER_NAME

    def __init__(
        self, width: int = 10, height: int = 10, channels: int = GRID_CHANNELS
    ):
        if int(width) < 4 or int(height) < 4:
            raise ValueError("grid width and height must be at least 4")
        if int(channels) < GRID_CHANNELS:
            raise ValueError(f"grid needs at least {GRID_CHANNELS} channels")
        self.width = int(width)
        self.height = int(height)
        self.channels = int(channels)

    @property
    def state_dim(self) -> int:
        return self.channels * self.height * self.width

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.channels, self.height, self.width)

    def encode(self, game: SnakeGame) -> np.ndarray:
        if game.width != self.width or game.height != self.height:
            raise ValueError(
                f"GridStateEncoder is {self.width}x{self.height} but the game board is "
                f"{game.width}x{game.height}"
            )
        grid = np.zeros((self.channels, self.height, self.width), dtype=np.float32)
        body: List[Position] = game.snake.cells()
        head = body[0]
        direction = int(game.snake.direction) % 4
        for x, y in body:
            grid[0, y, x] = 1.0
        grid[1, head[1], head[0]] = 1.0
        if game.food is not None:
            grid[2, game.food[1], game.food[0]] = 1.0
        grid[3 + direction, :, :] = 1.0
        if len(body) > 1:
            tail = body[-1]
            grid[7, tail[1], tail[0]] = 1.0
        return grid.reshape(-1)


def build_encoder(name: str, width: int = 10, height: int = 10):
    """Create a state encoder from its settings name."""
    key = str(name or "features").strip().lower()
    if key in ("features", "legacy", "state", "mlp"):
        return StateEncoder()
    if key == "extended":
        return ExtendedStateEncoder()
    if key in ("grid", "cnn"):
        return GridStateEncoder(width=width, height=height)
    raise ValueError(f"Unknown state encoder: {name!r}")


def encoder_for_architecture(architecture, width: int = 10, height: int = 10):
    """Create the encoder that matches saved architecture metadata."""
    arch = architecture if isinstance(architecture, dict) else {}
    if arch.get("network_type") == "cnn":
        return GridStateEncoder(
            width=int(arch.get("grid_width", width)),
            height=int(arch.get("grid_height", height)),
            channels=int(arch.get("grid_channels", GRID_CHANNELS)),
        )
    state_dim = arch.get("state_dim")
    if state_dim == STATE_DIM:
        return StateEncoder()
    if state_dim == EXTENDED_STATE_DIM:
        return ExtendedStateEncoder()
    raise ValueError(f"No encoder matches architecture state_dim={state_dim!r}")


def _obstacle_distance(
    start: Position,
    vector: Position,
    width: int,
    height: int,
    blocking: set[Position],
) -> int:
    """Cells (including the blocked one) until wall or body is hit."""
    x, y = start
    distance = 1
    while True:
        x += vector[0]
        y += vector[1]
        if not (0 <= x < width and 0 <= y < height):
            return distance
        if (x, y) in blocking:
            return distance
        distance += 1


def _flood_count(
    start: Position, blocked: set[Position], width: int, height: int
) -> int:
    """Number of cells reachable from *start* (inclusive) avoiding *blocked*."""
    if start in blocked:
        return 0
    seen = {start}
    queue: deque[Position] = deque([start])
    count = 0
    while queue:
        x, y = queue.popleft()
        count += 1
        for dx, dy in VECTORS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height:
                cell = (nx, ny)
                if cell not in seen and cell not in blocked:
                    seen.add(cell)
                    queue.append(cell)
    return count
