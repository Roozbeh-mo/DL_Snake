"""Food representation and spawning logic."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Set

from .snake import Position


@dataclass(frozen=True)
class Food:
    """An apple placed on the board."""

    position: Position


class FoodSpawner:
    """Places food uniformly at random on cells not occupied by the snake."""

    def __init__(self, rng: Optional[random.Random] = None):
        self.rng = rng or random.Random()

    def spawn(self, width: int, height: int, blocked: Set[Position]) -> Optional[Position]:
        """Return a free cell for the next apple, or ``None`` when the board is full."""
        free = [
            (x, y)
            for y in range(height)
            for x in range(width)
            if (x, y) not in blocked
        ]
        if not free:
            return None
        return self.rng.choice(free)
