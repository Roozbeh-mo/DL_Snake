"""Project-wide training statistics and per-episode history (JSON backed)."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import RewardConfig, TrainingConfig
from .json_manager import atomic_write_json, read_json

STATS_SCHEMA_VERSION = 1
HISTORY_SCHEMA_VERSION = 1


def now_iso() -> str:
    """Current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return max(0, int(value))


def _as_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


@dataclass
class ProjectStats:
    """Aggregate counters persisted in ``data/statistics.json``.

    Training counters (episodes, steps, apples, wins/losses/timeouts, score sum
    and survival sum) are updated only by training episodes.  Casual games
    (Live AI / Human Play) may raise the overall ``best_score`` record and set
    ``last_score`` but never dilute training averages.
    """

    schema_version: int = STATS_SCHEMA_VERSION
    total_episodes: int = 0
    total_steps: int = 0
    total_apples: int = 0
    total_wins: int = 0
    total_losses: int = 0
    total_timeouts: int = 0
    best_score: int = 0
    last_score: int = 0
    score_sum: int = 0
    survival_steps_sum: int = 0
    best_survival_steps: int = 0
    epsilon: float = 1.0
    training_runs: int = 0
    last_training_at: Optional[str] = None
    last_updated: Optional[str] = None
    training_config: Dict[str, Any] = field(default_factory=dict)
    reward_config: Dict[str, Any] = field(default_factory=dict)

    # ----------------------------- derived ----------------------------- #
    @property
    def avg_score(self) -> float:
        return self.score_sum / self.total_episodes if self.total_episodes else 0.0

    @property
    def avg_survival_steps(self) -> float:
        return self.survival_steps_sum / self.total_episodes if self.total_episodes else 0.0

    @property
    def win_rate(self) -> float:
        return self.total_wins / self.total_episodes if self.total_episodes else 0.0

    @property
    def loss_rate(self) -> float:
        return self.total_losses / self.total_episodes if self.total_episodes else 0.0

    @property
    def timeout_rate(self) -> float:
        return self.total_timeouts / self.total_episodes if self.total_episodes else 0.0

    # ----------------------------- mutations --------------------------- #
    def record_training_episode(
        self,
        *,
        score: int,
        steps: int,
        epsilon: float,
        won: bool = False,
        lost: bool = False,
        timeout: bool = False,
    ) -> None:
        self.total_episodes += 1
        self.total_steps += steps
        self.total_apples += score
        self.score_sum += score
        self.survival_steps_sum += steps
        self.best_survival_steps = max(self.best_survival_steps, steps)
        self.best_score = max(self.best_score, score)
        self.last_score = score
        if won:
            self.total_wins += 1
        if lost:
            self.total_losses += 1
        if timeout:
            self.total_timeouts += 1
        self.epsilon = float(epsilon)
        stamp = now_iso()
        self.last_training_at = stamp
        self.last_updated = stamp

    def record_casual_episode(self, score: int) -> None:
        self.best_score = max(self.best_score, int(score))
        self.last_score = int(score)
        self.last_updated = now_iso()

    # --------------------------- serialisation ------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProjectStats":
        """Build stats from untrusted JSON, replacing invalid fields by defaults."""
        data = data if isinstance(data, dict) else {}
        default = cls()
        active_config = data.get("training_config")
        reward_config = data.get("reward_config")
        return cls(
            schema_version=STATS_SCHEMA_VERSION,
            total_episodes=_as_int(data.get("total_episodes"), default.total_episodes),
            total_steps=_as_int(data.get("total_steps"), default.total_steps),
            total_apples=_as_int(data.get("total_apples"), default.total_apples),
            total_wins=_as_int(data.get("total_wins"), default.total_wins),
            total_losses=_as_int(data.get("total_losses"), default.total_losses),
            total_timeouts=_as_int(data.get("total_timeouts"), default.total_timeouts),
            best_score=_as_int(data.get("best_score"), default.best_score),
            last_score=_as_int(data.get("last_score"), default.last_score),
            score_sum=_as_int(data.get("score_sum"), default.score_sum),
            survival_steps_sum=_as_int(
                data.get("survival_steps_sum"), default.survival_steps_sum
            ),
            best_survival_steps=_as_int(
                data.get("best_survival_steps"), default.best_survival_steps
            ),
            epsilon=min(1.0, max(0.0, _as_float(data.get("epsilon"), default.epsilon))),
            training_runs=_as_int(data.get("training_runs"), default.training_runs),
            last_training_at=(
                data.get("last_training_at")
                if isinstance(data.get("last_training_at"), str)
                else None
            ),
            last_updated=(
                data.get("last_updated")
                if isinstance(data.get("last_updated"), str)
                else None
            ),
            training_config=dict(active_config) if isinstance(active_config, dict) else {},
            reward_config=dict(reward_config) if isinstance(reward_config, dict) else {},
        )


class StatisticsStore:
    """Thread-safe owner of project statistics and training history.

    The trainer writes to it from a background thread while the UI reads
    snapshots, therefore every public method is guarded by an ``RLock``.
    """

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.stats_path = self.data_dir / "statistics.json"
        self.history_path = self.data_dir / "training_history.json"
        self._lock = threading.RLock()
        self.stats = ProjectStats()
        self.history: List[Dict[str, Any]] = []
        self.load()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def load(self) -> None:
        with self._lock:
            raw_stats = read_json(self.stats_path, default=None)
            self.stats = (
                ProjectStats.from_dict(raw_stats) if isinstance(raw_stats, dict) else ProjectStats()
            )
            raw_history = read_json(self.history_path, default=None)
            records: Any = None
            if isinstance(raw_history, dict):
                records = raw_history.get("records")
            elif isinstance(raw_history, list):
                records = raw_history
            if isinstance(records, list):
                self.history = [dict(item) for item in records if isinstance(item, dict)]
            else:
                self.history = []

    def save_stats(self) -> None:
        with self._lock:
            self.stats.last_updated = now_iso()
            atomic_write_json(self.stats_path, self.stats.to_dict())

    def save_history(self) -> None:
        with self._lock:
            atomic_write_json(
                self.history_path,
                {"schema_version": HISTORY_SCHEMA_VERSION, "records": self.history},
                indent=None,
            )

    def save_all(self) -> None:
        with self._lock:
            self.save_stats()
            self.save_history()

    # ------------------------------------------------------------------ #
    # Snapshots (safe to use from another thread)
    # ------------------------------------------------------------------ #
    def snapshot(self) -> ProjectStats:
        with self._lock:
            return replace(
                self.stats,
                training_config=dict(self.stats.training_config),
                reward_config=dict(self.stats.reward_config),
            )

    def history_snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(record) for record in self.history]

    # ------------------------------------------------------------------ #
    # Recording
    # ------------------------------------------------------------------ #
    def begin_training_run(
        self, training_config: TrainingConfig, reward_config: RewardConfig
    ) -> int:
        """Register a fresh training session and return its run id."""
        with self._lock:
            self.stats.training_runs += 1
            self.stats.training_config = training_config.to_dict()
            self.stats.reward_config = reward_config.to_dict()
            return self.stats.training_runs

    def prepare_resume(
        self, training_config: TrainingConfig, reward_config: RewardConfig
    ) -> int:
        """Return the run id to continue, creating one if none is recorded yet."""
        with self._lock:
            if self.stats.training_runs < 1:
                self.stats.training_runs = 1
            self.stats.training_config = training_config.to_dict()
            self.stats.reward_config = reward_config.to_dict()
            return self.stats.training_runs

    def record_training_episode(
        self,
        *,
        run: int,
        score: int,
        steps: int,
        epsilon: float,
        loss: float = 0.0,
        reward: float = 0.0,
        won: bool = False,
        lost: bool = False,
        timeout: bool = False,
    ) -> Dict[str, Any]:
        """Update aggregate stats and append one history record.

        Returns the stored history record (including its global episode index).
        Disk writes are intentionally *not* performed here; the trainer calls
        :meth:`save_all` at checkpoints and when a session ends.
        """
        with self._lock:
            self.stats.record_training_episode(
                score=score,
                steps=steps,
                epsilon=epsilon,
                won=won,
                lost=lost,
                timeout=timeout,
            )
            termination = "win" if won else "collision" if lost else "timeout" if timeout else "unknown"
            record: Dict[str, Any] = {
                "episode": self.stats.total_episodes,
                "run": int(run),
                "score": int(score),
                "steps": int(steps),
                "epsilon": round(float(epsilon), 6),
                "avg_score": round(self.stats.avg_score, 4),
                "best_score": int(self.stats.best_score),
                "loss": round(float(loss), 6),
                "reward": round(float(reward), 4),
                "termination": termination,
                "timestamp": now_iso(),
            }
            self.history.append(record)
            return dict(record)

    def record_casual_episode(self, score: int) -> None:
        """Record a Live AI / Human Play episode (best & last score only)."""
        with self._lock:
            self.stats.record_casual_episode(score)
            self.save_stats()
