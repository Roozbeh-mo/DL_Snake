"""Snake primitives: directions, relative actions and the snake body."""

from __future__ import annotations

from collections import deque
from enum import IntEnum
from typing import Deque, Iterable, List, Tuple

Position = Tuple[int, int]  # (x = column, y = row); y grows downwards


class Direction(IntEnum):
    """Absolute directions in clockwise order (y axis points down)."""

    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


class Action(IntEnum):
    """Egocentric actions available to the agent.

    Because actions are relative to the current heading, a 180-degree reversal
    is impossible by construction.
    """

    STRAIGHT = 0
    RIGHT = 1
    LEFT = 2


ACTION_COUNT = len(Action)

# Unit vector for every direction, indexed by Direction value.
VECTORS: Tuple[Position, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))

OPPOSITE = {
    Direction.RIGHT: Direction.LEFT,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.UP: Direction.DOWN,
}


def rotate_direction(direction: Direction, action: Action) -> Direction:
    """Return the new absolute heading after taking a relative *action*."""
    if action == Action.STRAIGHT:
        return direction
    if action == Action.RIGHT:
        return Direction((int(direction) + 1) % 4)
    return Direction((int(direction) - 1) % 4)


def direction_from_key(key: object) -> Direction | None:
    """Map an absolute delta or a pygame-style key name to a Direction.

    ``key`` may be one of ``"up"``, ``"down"``, ``"left"``, ``"right"`` or a
    ``(dx, dy)`` tuple.  Unknown values return ``None``.
    """
    mapping = {"right": Direction.RIGHT, "down": Direction.DOWN, "left": Direction.LEFT, "up": Direction.UP}
    if isinstance(key, str):
        return mapping.get(key.lower())
    if isinstance(key, tuple) and len(key) == 2:
        for direction, vector in zip(Direction, VECTORS):
            if tuple(key) == vector:
                return direction
    return None


class Snake:
    """The snake body.  The head is always ``body[0]``."""

    def __init__(self, body: Iterable[Position], direction: Direction = Direction.RIGHT):
        self.body: Deque[Position] = deque(body)
        if not self.body:
            raise ValueError("A snake needs at least one body segment")
        self.direction: Direction = Direction(direction)

    @property
    def head(self) -> Position:
        return self.body[0]

    @property
    def tail(self) -> Position:
        return self.body[-1]

    @property
    def length(self) -> int:
        return len(self.body)

    def cells(self) -> List[Position]:
        """Return body cells from head to tail."""
        return list(self.body)

    def occupies(self, cell: Position) -> bool:
        return cell in self.body
