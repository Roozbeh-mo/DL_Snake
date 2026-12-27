"""Central configuration for DL Snake.

Every tunable parameter of the project lives here as a small, validated
dataclass.  The module has no heavy dependencies so it can be imported by the
game engine, the RL environment, the trainer and the UI alike.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Type, TypeVar

# --------------------------------------------------------------------------- #
# Project paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


class ConfigError(ValueError):
    """Raised when a configuration value is missing or out of range."""


T = TypeVar("T")


def _number(value: Any, default: T, *, integer: bool) -> T:
    """Coerce *value* to int/float, falling back to *default* when unusable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    if integer:
        return int(round(value))  # type: ignore[return-value]
    return float(value)  # type: ignore[return-value]


def _int(value: Any, default: int) -> int:
    return _number(value, default, integer=True)


def _float(value: Any, default: float) -> float:
    return _number(value, default, integer=False)


def _state_encoder(value: Any, default: str) -> str:
    return value if isinstance(value, str) and value in ("features", "grid") else default


def _bool(value: Any, default: bool) -> bool:
    return value if isinstance(value, bool) else default


def _check_range(name: str, value: float, low: float, high: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{name} must be a number")
    if not math.isfinite(float(value)) or not (low <= value <= high):
        raise ConfigError(f"{name} must be between {low:g} and {high:g} (got {value!r})")


def _check_int(name: str, value: int, low: int, high: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ConfigError(f"{name} must be an integer")
    if not (low <= value <= high):
        raise ConfigError(f"{name} must be between {low} and {high} (got {value})")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class GameConfig:
    """Geometry of the board (10 x 10 as required by the specification)."""

    width: int = 10
    height: int = 10

    def validate(self) -> None:
        _check_int("width", self.width, 4, 40)
        _check_int("height", self.height, 4, 40)

    @property
    def cell_count(self) -> int:
        return self.width * self.height

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GameConfig":
        data = data if isinstance(data, dict) else {}
        default = cls()
        return cls(
            width=_int(data.get("width", default.width), default.width),
            height=_int(data.get("height", default.height), default.height),
        )


@dataclass
class TrainingConfig:
    """Hyper-parameters of the DQN training loop."""

    episodes: int = 400  # episodes per training / resume session
    learning_rate: float = 0.001
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.02
    epsilon_decay: float = 0.99
    target_update_freq: int = 500
    hidden_layers: int = 2
    neurons: int = 128
    replay_capacity: int = 50_000
    batch_size: int = 64
    learning_starts: int = 500
    max_steps_without_food: int = 300
    checkpoint_interval: int = 50
    # "features": 18-feature vector + MLP; "grid": full board grid + CNN.
    state_encoder: str = "grid"
    double_dqn: bool = True
    learning_rate_decay: float = 0.999  # per-episode multiplier; 1.0 = disabled
    learning_rate_min: float = 5e-5

    def validate(self) -> None:
        _check_int("episodes", self.episodes, 1, 1_000_000)
        _check_range("learning_rate", self.learning_rate, 1e-5, 0.1)
        _check_range("gamma", self.gamma, 0.5, 0.9999)
        _check_range("epsilon_start", self.epsilon_start, 0.0, 1.0)
        _check_range("epsilon_min", self.epsilon_min, 0.0, 1.0)
        _check_range("epsilon_decay", self.epsilon_decay, 0.5, 1.0)
        _check_int("target_update_freq", self.target_update_freq, 1, 1_000_000)
        _check_int("hidden_layers", self.hidden_layers, 1, 5)
        _check_int("neurons", self.neurons, 8, 1024)
        _check_int("replay_capacity", self.replay_capacity, 100, 2_000_000)
        _check_int("batch_size", self.batch_size, 8, 2048)
        _check_int("learning_starts", self.learning_starts, 0, 2_000_000)
        _check_int("max_steps_without_food", self.max_steps_without_food, 10, 5000)
        _check_int("checkpoint_interval", self.checkpoint_interval, 1, 100_000)
        if not isinstance(self.state_encoder, str) or self.state_encoder not in ("features", "grid"):
            raise ConfigError("state_encoder must be 'features' or 'grid'")
        if not isinstance(self.double_dqn, bool):
            raise ConfigError("double_dqn must be true or false")
        _check_range("learning_rate_decay", self.learning_rate_decay, 0.9, 1.0)
        _check_range("learning_rate_min", self.learning_rate_min, 1e-5, 0.1)
        if self.learning_rate_min > self.learning_rate:
            raise ConfigError("learning_rate_min cannot be greater than learning_rate")
        if self.epsilon_min > self.epsilon_start:
            raise ConfigError("epsilon_min cannot be greater than epsilon_start")
        if self.batch_size > self.replay_capacity:
            raise ConfigError("batch_size cannot be greater than replay_capacity")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        data = data if isinstance(data, dict) else {}
        d = cls()
        return cls(
            episodes=_int(data.get("episodes", d.episodes), d.episodes),
            learning_rate=_float(data.get("learning_rate", d.learning_rate), d.learning_rate),
            gamma=_float(data.get("gamma", d.gamma), d.gamma),
            epsilon_start=_float(data.get("epsilon_start", d.epsilon_start), d.epsilon_start),
            epsilon_min=_float(data.get("epsilon_min", d.epsilon_min), d.epsilon_min),
            epsilon_decay=_float(data.get("epsilon_decay", d.epsilon_decay), d.epsilon_decay),
            target_update_freq=_int(
                data.get("target_update_freq", d.target_update_freq), d.target_update_freq
            ),
            hidden_layers=_int(data.get("hidden_layers", d.hidden_layers), d.hidden_layers),
            neurons=_int(data.get("neurons", d.neurons), d.neurons),
            replay_capacity=_int(
                data.get("replay_capacity", d.replay_capacity), d.replay_capacity
            ),
            batch_size=_int(data.get("batch_size", d.batch_size), d.batch_size),
            learning_starts=_int(
                data.get("learning_starts", d.learning_starts), d.learning_starts
            ),
            max_steps_without_food=_int(
                data.get("max_steps_without_food", d.max_steps_without_food),
                d.max_steps_without_food,
            ),
            checkpoint_interval=_int(
                data.get("checkpoint_interval", d.checkpoint_interval), d.checkpoint_interval
            ),
            state_encoder=_state_encoder(
                data.get("state_encoder", d.state_encoder), d.state_encoder
            ),
            double_dqn=_bool(data.get("double_dqn", d.double_dqn), d.double_dqn),
            learning_rate_decay=_float(
                data.get("learning_rate_decay", d.learning_rate_decay),
                d.learning_rate_decay,
            ),
            learning_rate_min=_float(
                data.get("learning_rate_min", d.learning_rate_min), d.learning_rate_min
            ),
        )


@dataclass
class RewardConfig:
    """Reward shaping coefficients.

    ``distance_reward`` is a potential-based shaping term: the agent receives
    ``+distance_reward`` for every step that brings it one cell closer to the
    apple and ``-distance_reward`` for moving away.  ``step_penalty`` and
    ``repeat_penalty`` discourage endless loops, while ``truncation_penalty``
    ends episodes that wander too long without food.
    """

    food_reward: float = 10.0
    death_penalty: float = 10.0
    step_penalty: float = 0.01
    distance_reward: float = 0.2
    repeat_penalty: float = 0.1
    truncation_penalty: float = 5.0
    win_reward: float = 50.0

    def validate(self) -> None:
        _check_range("food_reward", self.food_reward, 0.0, 1000.0)
        _check_range("death_penalty", self.death_penalty, 0.0, 1000.0)
        _check_range("step_penalty", self.step_penalty, 0.0, 10.0)
        _check_range("distance_reward", self.distance_reward, 0.0, 10.0)
        _check_range("repeat_penalty", self.repeat_penalty, 0.0, 10.0)
        _check_range("truncation_penalty", self.truncation_penalty, 0.0, 1000.0)
        _check_range("win_reward", self.win_reward, 0.0, 1000.0)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RewardConfig":
        data = data if isinstance(data, dict) else {}
        d = cls()
        return cls(
            food_reward=_float(data.get("food_reward", d.food_reward), d.food_reward),
            death_penalty=_float(data.get("death_penalty", d.death_penalty), d.death_penalty),
            step_penalty=_float(data.get("step_penalty", d.step_penalty), d.step_penalty),
            distance_reward=_float(
                data.get("distance_reward", d.distance_reward), d.distance_reward
            ),
            repeat_penalty=_float(
                data.get("repeat_penalty", d.repeat_penalty), d.repeat_penalty
            ),
            truncation_penalty=_float(
                data.get("truncation_penalty", d.truncation_penalty), d.truncation_penalty
            ),
            win_reward=_float(data.get("win_reward", d.win_reward), d.win_reward),
        )


@dataclass
class PlaybackConfig:
    """Settings that affect the graphical live playback."""

    live_speed: float = 8.0  # decision steps per second in Live AI mode
    human_speed: float = 8.0  # steps per second in Human Play mode

    def validate(self) -> None:
        _check_range("live_speed", self.live_speed, 1.0, 300.0)
        _check_range("human_speed", self.human_speed, 2.0, 30.0)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlaybackConfig":
        data = data if isinstance(data, dict) else {}
        d = cls()
        return cls(
            live_speed=_float(data.get("live_speed", d.live_speed), d.live_speed),
            human_speed=_float(data.get("human_speed", d.human_speed), d.human_speed),
        )


@dataclass
class Settings:
    """Aggregate of every user-tunable section."""

    training: TrainingConfig = field(default_factory=TrainingConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    playback: PlaybackConfig = field(default_factory=PlaybackConfig)

    def validate(self) -> None:
        self.training.validate()
        self.reward.validate()
        self.playback.validate()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "training": self.training.to_dict(),
            "reward": self.reward.to_dict(),
            "playback": self.playback.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Settings":
        data = data if isinstance(data, dict) else {}
        return cls(
            training=TrainingConfig.from_dict(data.get("training", {}) or {}),
            reward=RewardConfig.from_dict(data.get("reward", {}) or {}),
            playback=PlaybackConfig.from_dict(data.get("playback", {}) or {}),
        )


# Fields exposed in the Settings panel: (section, attribute, min, max, step, integer)
SETTINGS_FIELDS = (
    ("training", "episodes", 1, 1_000_000, 10, True),
    ("training", "learning_rate", 1e-5, 0.1, 0.0005, False),
    ("training", "learning_rate_decay", 0.9, 1.0, 0.001, False),
    ("training", "learning_rate_min", 1e-5, 0.1, 1e-5, False),
    ("training", "gamma", 0.5, 0.9999, 0.01, False),
    ("training", "epsilon_start", 0.0, 1.0, 0.05, False),
    ("training", "epsilon_min", 0.0, 1.0, 0.01, False),
    ("training", "epsilon_decay", 0.5, 1.0, 0.001, False),
    ("training", "target_update_freq", 1, 1_000_000, 50, True),
    ("training", "hidden_layers", 1, 5, 1, True),
    ("training", "neurons", 8, 1024, 16, True),
    ("training", "replay_capacity", 100, 2_000_000, 1000, True),
    ("training", "batch_size", 8, 2048, 16, True),
    ("training", "learning_starts", 0, 2_000_000, 100, True),
    ("training", "max_steps_without_food", 10, 5000, 10, True),
    ("training", "checkpoint_interval", 1, 100_000, 10, True),
    ("reward", "food_reward", 0.0, 1000.0, 1.0, False),
    ("reward", "death_penalty", 0.0, 1000.0, 1.0, False),
    ("reward", "step_penalty", 0.0, 10.0, 0.005, False),
    ("reward", "distance_reward", 0.0, 10.0, 0.05, False),
    ("reward", "repeat_penalty", 0.0, 10.0, 0.05, False),
    ("reward", "truncation_penalty", 0.0, 1000.0, 1.0, False),
    ("reward", "win_reward", 0.0, 1000.0, 5.0, False),
    ("playback", "live_speed", 1.0, 300.0, 1.0, False),
    ("playback", "human_speed", 2.0, 30.0, 0.5, False),
)
