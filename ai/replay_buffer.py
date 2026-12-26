"""Pre-allocated experience replay buffer (circular, numpy backed)."""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReplayBatch:
    """A batch of transitions sampled from the buffer.

    ``dones`` is the *terminal* mask: 1.0 only for true terminal states
    (death or win) so that the Bellman target is not bootstrapped through them.
    Time-limit truncations are stored with ``done = 0`` and remain bootstrapped.
    """

    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    dones: np.ndarray


class ReplayBuffer:
    """Fixed-capacity ring buffer of ``(s, a, r, s', done)`` transitions."""

    def __init__(self, capacity: int, state_dim: int, seed: int | None = None):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        if state_dim < 1:
            raise ValueError("state_dim must be positive")
        self._capacity = int(capacity)
        self._state_dim = int(state_dim)
        self._states = np.zeros((self._capacity, self._state_dim), dtype=np.float32)
        self._next_states = np.zeros((self._capacity, self._state_dim), dtype=np.float32)
        self._actions = np.zeros(self._capacity, dtype=np.int64)
        self._rewards = np.zeros(self._capacity, dtype=np.float32)
        self._dones = np.zeros(self._capacity, dtype=np.float32)
        self._pointer = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def __len__(self) -> int:
        return self._size

    def clear(self) -> None:
        self._pointer = 0
        self._size = 0

    def save(self, path) -> None:
        """Write the transitions to disk, oldest first."""
        order = (np.arange(self._size) + self._pointer - self._size) % self._capacity
        tmp = f"{path}.tmp"
        with open(tmp, "wb") as handle:
            np.savez_compressed(
                handle,
                states=self._states[order],
                actions=self._actions[order],
                rewards=self._rewards[order],
                next_states=self._next_states[order],
                dones=self._dones[order],
            )
        os.replace(tmp, path)

    def load(self, path) -> None:
        """Refill from :meth:`save`; a missing or unusable file is ignored."""
        try:
            with np.load(path) as data:
                rows = [data[k][-self._capacity :] for k in
                        ("states", "actions", "rewards", "next_states", "dones")]
            if rows[0].shape[1] != self._state_dim:
                return
            for row in zip(*rows):
                self.add(*row)
        except (OSError, KeyError, ValueError, IndexError, zipfile.BadZipFile):
            return

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool | float,
    ) -> None:
        index = self._pointer
        self._states[index] = np.asarray(state, dtype=np.float32)
        self._next_states[index] = np.asarray(next_state, dtype=np.float32)
        self._actions[index] = int(action)
        self._rewards[index] = float(reward)
        self._dones[index] = 1.0 if float(done) >= 0.5 else 0.0
        self._pointer = (index + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)

    def sample(self, batch_size: int) -> ReplayBatch:
        """Sample *batch_size* transitions uniformly with replacement."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self._size < batch_size:
            raise ValueError(
                f"Not enough transitions to sample {batch_size} (have {self._size})"
            )
        indices = self._rng.integers(0, self._size, size=batch_size)
        return ReplayBatch(
            states=self._states[indices].copy(),
            actions=self._actions[indices].copy(),
            rewards=self._rewards[indices].copy(),
            next_states=self._next_states[indices].copy(),
            dones=self._dones[indices].copy(),
        )
