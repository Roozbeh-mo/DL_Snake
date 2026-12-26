"""Optional action-masking helpers for Phase 3 experiments.

The mask removes only actions that are *certain* to collide on the very next
step.  The state encoder's danger features (observation[0:3]) already use the
exact engine rules (tail-vacating body, wall boundaries), so a danger flag of
1.0 means the action is truly illegal on this tick, not merely risky.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from game.snake import VECTORS

# Channel indices used by GridStateEncoder (keep in sync with ai.state_encoder).
_GRID_BODY = 0
_GRID_HEAD = 1
_GRID_DIR_START = 3
_GRID_TAIL = 7
# Direction turn (in clockwise quarter turns) for STRAIGHT, RIGHT, LEFT.
_ACTION_TURNS = (0, 1, 3)


def legal_action_mask_from_observation(observation: np.ndarray) -> np.ndarray:
    """Return a boolean mask (True = legal) from the immediate danger features."""
    obs = np.asarray(observation, dtype=np.float32)
    if obs.shape[-1] < 3:
        raise ValueError("observation must contain the three danger features")
    return obs[..., :3] < 0.5


def legal_action_mask_from_grid(
    states: np.ndarray, channels: int, height: int, width: int
) -> np.ndarray:
    """Return a boolean mask (True = legal) from full-board grid observations.

    The head position and heading are read from the head and direction planes,
    and collision is checked with the same rule as the legacy encoder: the tail
    cell vacates on the next move.  Accepts one grid or a batch of grids.
    """
    arr = np.asarray(states, dtype=np.float32)
    channels, height, width = int(channels), int(height), int(width)
    if arr.shape[-1] != channels * height * width:
        raise ValueError("grid state size does not match channels x height x width")
    leading = arr.shape[:-1]
    grids = arr.reshape(-1, channels, height, width)
    masks = np.ones((grids.shape[0], 3), dtype=bool)
    for index, grid in enumerate(grids):
        head_plane = grid[_GRID_HEAD]
        if not bool(np.any(head_plane >= 0.5)):
            # Empty observation: keep all actions legal so behaviour stays defined.
            continue
        head_pos = int(np.argmax(head_plane))
        head_y, head_x = divmod(head_pos, width)
        direction_planes = grid[_GRID_DIR_START : _GRID_DIR_START + 4].reshape(4, -1)
        direction = int(np.argmax(direction_planes.mean(axis=1)))
        blocking = grid[_GRID_BODY] >= 0.5
        tail_plane = grid[_GRID_TAIL]
        if bool(np.any(tail_plane >= 0.5)):
            tail_pos = int(np.argmax(tail_plane))
            tail_y, tail_x = divmod(tail_pos, width)
            if (tail_y, tail_x) != (head_y, head_x):
                blocking = blocking.copy()
                blocking[tail_y, tail_x] = False
        for action, turn in enumerate(_ACTION_TURNS):
            new_direction = (direction + turn) % 4
            dx, dy = VECTORS[new_direction]
            nx, ny = head_x + dx, head_y + dy
            masks[index, action] = (
                0 <= nx < width
                and 0 <= ny < height
                and not bool(blocking[ny, nx])
            )
    return masks.reshape(leading + (3,))


def legal_action_mask_from_states(states: np.ndarray, architecture) -> np.ndarray:
    """Legal-action mask for either feature vectors or grid architectures."""
    if isinstance(architecture, dict) and architecture.get("network_type") == "cnn":
        return legal_action_mask_from_grid(
            states,
            int(architecture["grid_channels"]),
            int(architecture["grid_height"]),
            int(architecture["grid_width"]),
        )
    return legal_action_mask_from_observation(states)


def danger_flags_from_states(states: np.ndarray, architecture) -> np.ndarray:
    """Inverse of :func:`legal_action_mask_from_states` (True = fatal next step)."""
    return ~legal_action_mask_from_states(states, architecture)


def select_masked_action(q_values: np.ndarray, legal_mask: np.ndarray) -> Tuple[int, np.ndarray]:
    """Greedy selection among legal actions.

    Returns ``(action, effective_q)`` where ``effective_q`` has illegal actions
    replaced by ``-inf``.  When all actions are illegal (a forced dead end) the
    raw argmax is returned as a deterministic fallback; the caller can inspect
    the mask to detect this case.
    """
    q = np.asarray(q_values, dtype=np.float64)
    legal = np.asarray(legal_mask, dtype=bool)
    if q.shape != legal.shape:
        raise ValueError("q_values and legal_mask must have the same shape")
    if bool(np.any(legal)):
        effective = np.where(legal, q, -np.inf)
        return int(np.argmax(effective)), effective
    return int(np.argmax(q)), q.copy()
