"""Experimental reward wrappers for Phase 3 (not used by the default app)."""

from __future__ import annotations

from collections import deque
from typing import Optional

from ai.state_encoder import StateEncoder
from game.environment import SnakeEnvironment, StepOutput


def _flood_count(start, blocked, width: int, height: int) -> int:
    if start in blocked:
        return 0
    seen = {start}
    queue = deque([start])
    count = 0
    vectors = ((1, 0), (0, 1), (-1, 0), (0, -1))
    while queue:
        x, y = queue.popleft()
        count += 1
        for dx, dy in vectors:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height:
                cell = (nx, ny)
                if cell not in seen and cell not in blocked:
                    seen.add(cell)
                    queue.append(cell)
    return count


class TrapPenaltyEnvironment(SnakeEnvironment):
    """Adds a one-time penalty when the snake *enters* a closed pocket.

    A pocket is detected when reachable free space around the head becomes
    smaller than the snake length after a move that started outside such a
    pocket.  Moves that are already inside a pocket get no repeated penalty.
    The base environment's rewards, dynamics and termination rules are
    unchanged.
    """

    def __init__(self, *, trap_penalty: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.trap_penalty = float(trap_penalty)
        if self.trap_penalty < 0:
            raise ValueError("trap_penalty must be non-negative")

    def _space_and_length(self):
        game = self.game
        body = list(game.snake.cells())
        head = body[0]
        space = _flood_count(
            head, set(body[1:]), game.width, game.height
        )
        return space, len(body)

    def step(self, action=None) -> StepOutput:
        if self._done:
            raise RuntimeError("Episode has ended; call reset() before step()")
        pre_space, pre_length = self._space_and_length()
        was_trapped = pre_space < pre_length
        output = super().step(action)
        reward = float(output.reward)
        trap_entered = False
        if not output.terminated and not output.truncated:
            post_space, post_length = self._space_and_length()
            if (not was_trapped) and post_space < post_length:
                trap_entered = True
                reward -= self.trap_penalty
        info = dict(output.info)
        info["trap_entered"] = trap_entered
        return StepOutput(
            observation=output.observation,
            reward=reward,
            terminated=output.terminated,
            truncated=output.truncated,
            info=info,
        )
