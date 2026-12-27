"""Reinforcement-learning environment wrapping the pure Snake engine.

The environment owns the MDP view of the game:
    reset() -> observation
    step(action) -> (observation, reward, terminated, truncated, info)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from ai.state_encoder import StateEncoder, build_encoder
from config import GameConfig, RewardConfig, Settings
from .engine import CollisionType, SnakeGame, StepResult
from .snake import Action, Position


@dataclass(frozen=True)
class StepOutput:
    """Result of a single environment step."""

    observation: np.ndarray
    reward: float
    terminated: bool  # true only for real terminal states (death or win)
    truncated: bool  # true when the step budget without food is exhausted
    info: Dict[str, Any] = field(default_factory=dict)


class SnakeEnvironment:
    """MDP interface around :class:`SnakeGame` with reward shaping."""

    def __init__(
        self,
        game_config: Optional[GameConfig] = None,
        reward_config: Optional[RewardConfig] = None,
        max_steps_without_food: int = 120,
        seed: Optional[int] = None,
        encoder: Optional[StateEncoder] = None,
    ):
        self.game_config = game_config or GameConfig()
        self.reward_config = reward_config or RewardConfig()
        self.reward_config.validate()
        self.max_steps_without_food = int(max_steps_without_food)
        if self.max_steps_without_food < 1:
            raise ValueError("max_steps_without_food must be positive")
        self.encoder = encoder or StateEncoder()
        self.game = SnakeGame(self.game_config, seed=seed)
        self._done = False

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        seed: Optional[int] = None,
        encoder: Optional[StateEncoder] = None,
    ) -> "SnakeEnvironment":
        game_config = GameConfig()
        if encoder is None:
            encoder = build_encoder(
                settings.training.state_encoder, game_config.width, game_config.height
            )
        return cls(
            game_config=game_config,
            reward_config=settings.reward,
            max_steps_without_food=settings.training.max_steps_without_food,
            seed=seed,
            encoder=encoder,
        )

    @property
    def state_dim(self) -> int:
        return self.encoder.state_dim

    @property
    def done(self) -> bool:
        return self._done

    # ------------------------------------------------------------------ #
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset the game and return the initial observation."""
        self.game.reset(seed=seed)
        self._done = False
        return self.observation()

    def observation(self) -> np.ndarray:
        return self.encoder.encode(self.game)

    # ------------------------------------------------------------------ #
    def step(self, action: Optional[Action | int] = None) -> StepOutput:
        """Apply *action* (or the queued human turn when ``None``)."""
        if self._done:
            raise RuntimeError("Episode has ended; call reset() before step()")

        game = self.game
        rewards = self.reward_config
        previous_head = game.snake.head
        previous_food = game.food
        previous_distance = (
            _manhattan(previous_head, previous_food) if previous_food is not None else 0
        )

        result: StepResult = game.step(action)

        reward = 0.0
        if result.ate_food:
            reward += rewards.food_reward
            if result.won:
                reward += rewards.win_reward
        elif result.collision != CollisionType.NONE:
            reward -= rewards.death_penalty
        else:
            # Ordinary move: small cost of living + potential-based shaping
            # towards the apple + penalty for revisiting old cells.
            reward -= rewards.step_penalty
            if previous_food is not None:
                new_distance = _manhattan(game.snake.head, previous_food)
                reward += rewards.distance_reward * (previous_distance - new_distance)
            if result.revisited:
                reward -= rewards.repeat_penalty

        terminated = result.collision != CollisionType.NONE or result.won
        truncated = False
        if not terminated and game.steps_since_food >= self.max_steps_without_food:
            truncated = True
            reward -= rewards.truncation_penalty

        self._done = terminated or truncated
        info: Dict[str, Any] = {
            "score": game.score,
            "steps": game.steps,
            "ate_food": result.ate_food,
            "revisited": result.revisited,
            "collision": result.collision.value,
            "won": result.won,
            "steps_since_food": game.steps_since_food,
        }
        return StepOutput(
            observation=self.observation(),
            reward=float(reward),
            terminated=terminated,
            truncated=truncated,
            info=info,
        )


def _manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
