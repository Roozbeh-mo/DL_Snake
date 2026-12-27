"""Training loop, session factories and the thread-safe background worker."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from config import GameConfig, Settings
from game.environment import SnakeEnvironment
from game.snake import ACTION_COUNT
from storage.checkpoint_manager import CheckpointError, CheckpointManager
from .model import make_architecture, validate_architecture
from .state_encoder import build_encoder, encoder_for_architecture
from storage.statistics_store import StatisticsStore
from .agent import DQNAgent
from .replay_buffer import ReplayBuffer

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[Dict[str, Any]], None]


@dataclass
class TrainingSummary:
    """Final outcome of one training (or resume) session."""

    run_id: int
    episodes_completed: int
    episodes_target: int
    stopped: bool
    steps: int = 0
    apples: int = 0
    mean_score: float = 0.0
    best_score: int = 0
    final_epsilon: float = 1.0
    duration_s: float = 0.0
    checkpoint_saved: bool = False
    model_exported: bool = False
    persistence_error: Optional[str] = None


class TrainingSession:
    """Synchronous DQN training loop.

    A session owns an agent, an environment and a replay buffer for one
    training run.  :meth:`run` can be called directly (tests, scripts) or from
    :class:`TrainingWorker` on a background thread.  Persistence is throttled:
    per-episode updates stay in memory, while stats, history, checkpoint and
    the exported model are written at checkpoints and at the end of the session.
    """

    def __init__(
        self,
        *,
        agent: DQNAgent,
        env: SnakeEnvironment,
        store: StatisticsStore,
        checkpoints: CheckpointManager,
        settings: Settings,
        run_id: int,
        buffer: Optional[ReplayBuffer] = None,
        progress_callback: Optional[ProgressCallback] = None,
        resumed_from_episode: int = 0,
    ):
        self.agent = agent
        self.env = env
        self.store = store
        self.checkpoints = checkpoints
        self.settings = Settings.from_dict(settings.to_dict())
        self.settings.validate()
        self.run_id = int(run_id)
        self.resumed_from_episode = int(resumed_from_episode)
        self.progress_callback = progress_callback
        self.buffer = buffer or ReplayBuffer(
            self.settings.training.replay_capacity, env.state_dim
        )
        self._recent_scores: Deque[int] = deque(maxlen=60)

    # ------------------------------------------------------------------ #
    def run(
        self,
        episodes: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> TrainingSummary:
        """Train for *episodes* episodes (defaults to ``settings.training.episodes``)."""
        cfg = self.settings.training
        target_episodes = int(episodes if episodes is not None else cfg.episodes)
        if target_episodes < 1:
            raise ValueError("episodes must be at least 1")
        callback = progress_callback if progress_callback is not None else self.progress_callback
        warmup = max(int(cfg.learning_starts), int(cfg.batch_size))
        checkpoint_interval = max(1, int(cfg.checkpoint_interval))

        started_at = time.perf_counter()
        recent: Deque[int] = deque(maxlen=60)
        completed = 0
        run_steps = 0
        run_apples = 0
        run_score_sum = 0
        run_best = 0
        run_loss_sum = 0.0
        run_loss_count = 0
        last_loss = 0.0
        last_reward = 0.0
        last_score = 0
        last_epsilon = self.agent.epsilon
        last_episode_record: Optional[Dict[str, Any]] = None
        stopped = False
        persistence_error: Optional[str] = None
        checkpoint_saved = False
        model_exported = False
        best_run_score = self._previous_best_score()

        for episode_index in range(target_episodes):
            if stop_event is not None and stop_event.is_set():
                stopped = True
                break

            observation = self.env.reset()
            losses: List[float] = []
            episode_return = 0.0
            episode_steps = 0
            won = False
            terminated = False
            truncated = False
            score = 0

            while True:
                action = self.agent.select_action(observation, epsilon=self.agent.epsilon)
                output = self.env.step(action)
                # ``terminated`` is the bootstrap mask: truncations keep bootstrapping.
                self.buffer.add(
                    observation,
                    action,
                    output.reward,
                    output.observation,
                    1.0 if output.terminated else 0.0,
                )
                episode_return += output.reward
                observation = output.observation
                if len(self.buffer) >= warmup:
                    batch = self.buffer.sample(int(cfg.batch_size))
                    losses.append(self.agent.learn(batch))
                episode_steps += 1
                score = int(output.info.get("score", 0))
                won = bool(output.info.get("won", False))
                terminated = output.terminated
                truncated = output.truncated
                if terminated or truncated:
                    break

            self.agent.decay_epsilon()
            self.agent.decay_learning_rate()
            last_epsilon = self.agent.epsilon
            mean_loss = float(np.mean(losses)) if losses else 0.0
            lost = terminated and not won
            record = self.store.record_training_episode(
                run=self.run_id,
                score=score,
                steps=episode_steps,
                epsilon=self.agent.epsilon,
                loss=mean_loss,
                reward=episode_return,
                won=won,
                lost=lost,
                timeout=truncated,
            )
            last_episode_record = record
            completed += 1
            run_steps += episode_steps
            run_apples += score
            run_score_sum += score
            run_best = max(run_best, score)
            if score > best_run_score:
                best_run_score = score
                total_episodes = self.store.snapshot().total_episodes
                best_error = self._save_best_model(score, total_episodes)
                if best_error:
                    persistence_error = (
                        f"{persistence_error}; {best_error}"
                        if persistence_error
                        else best_error
                    )
            if losses:
                run_loss_sum += mean_loss
                run_loss_count += 1
            last_loss = mean_loss
            last_reward = episode_return
            last_score = score
            recent.append(score)
            self._recent_scores = recent

            is_last = episode_index + 1 == target_episodes
            if (episode_index + 1) % checkpoint_interval == 0 or is_last:
                error, saved_checkpoint, _ = self._persist(
                    run_episode=completed, export_model=False
                )
                if error:
                    persistence_error = error
                if saved_checkpoint:
                    checkpoint_saved = True

            self._emit(
                callback,
                target_episodes=target_episodes,
                completed=completed,
                started_at=started_at,
                recent=recent,
                run_steps=run_steps,
                run_score_sum=run_score_sum,
                run_best=run_best,
                last_score=last_score,
                last_loss=last_loss,
                last_reward=last_reward,
                last_epsilon=last_epsilon,
                last_episode=last_episode_record,
                persistence_error=persistence_error,
                status="training",
            )

        # Final flush: always export the learned policy when at least one
        # episode was completed so Live AI can use it immediately.
        if completed > 0:
            error, saved_checkpoint, saved_model = self._persist(
                run_episode=completed, export_model=True
            )
            if error:
                persistence_error = error
            if saved_checkpoint:
                checkpoint_saved = True
            if saved_model:
                model_exported = True

        duration = time.perf_counter() - started_at
        summary = TrainingSummary(
            run_id=self.run_id,
            episodes_completed=completed,
            episodes_target=target_episodes,
            stopped=stopped,
            steps=run_steps,
            apples=run_apples,
            mean_score=(run_score_sum / completed) if completed else 0.0,
            best_score=run_best,
            final_epsilon=last_epsilon,
            duration_s=duration,
            checkpoint_saved=checkpoint_saved,
            model_exported=model_exported,
            persistence_error=persistence_error,
        )
        return summary

    # ------------------------------------------------------------------ #
    def _previous_best_score(self) -> int:
        """Best score that must be beaten before ``best_dqn_model.pt`` changes.

        The saved best model protects its record across fresh training runs:
        a new run (or a resume) only replaces the file when an episode scores
        strictly higher than the record stored in the file.
        """
        best = -1
        for record in self.store.history_snapshot():
            if record.get("run") != self.run_id:
                continue
            value = record.get("score")
            if isinstance(value, int) and not isinstance(value, bool):
                best = max(best, value)
        metadata = self.checkpoints.best_model_metadata()
        if metadata is not None:
            best = max(best, int(metadata["best_score"]))
        return best

    def _save_best_model(self, score: int, episode: int) -> Optional[str]:
        """Write the best-so-far model; returns an error string on failure."""
        state_encoder = getattr(self.env.encoder, "name", "legacy")
        try:
            self.checkpoints.save_best_model(
                policy_network=self.agent.policy_network,
                trained_episodes=int(episode),
                best_score=int(score),
                best_episode=int(episode),
                run_id=self.run_id,
                action_masking=self.agent.action_masking,
                state_encoder=state_encoder,
            )
            return None
        except Exception as exc:  # disk full, permissions, ...
            logger.exception("Could not save best model")
            return f"best model: {exc}"

    # ------------------------------------------------------------------ #
    def _persist(
        self, run_episode: int, export_model: bool
    ) -> Tuple[Optional[str], bool, bool]:
        """Write stats, history, checkpoint and optionally the exported model.

        Each artifact is written independently so that one failure (for example
        a full disk while saving statistics) never prevents the others.  Returns
        ``(error_message, checkpoint_saved, model_saved)``.
        """
        errors: List[str] = []
        checkpoint_saved = False
        model_saved = False
        stats_view = self.store.snapshot()
        try:
            self.store.save_all()
        except Exception as exc:  # disk full, permissions, ...
            logger.exception("Could not save statistics")
            errors.append(f"statistics: {exc}")
        state_encoder = getattr(self.env.encoder, "name", "legacy")
        try:
            self.checkpoints.save_checkpoint(
                policy_network=self.agent.policy_network,
                target_network=self.agent.target_network,
                optimizer=self.agent.optimizer,
                epsilon=self.agent.epsilon,
                updates=self.agent.updates,
                run_episode=run_episode,
                trained_episodes=stats_view.total_episodes,
                training_config=self.settings.training,
                reward_config=self.settings.reward,
                action_masking=self.agent.action_masking,
                state_encoder=state_encoder,
            )
            checkpoint_saved = True
        except Exception as exc:
            logger.exception("Could not save checkpoint")
            errors.append(f"checkpoint: {exc}")
        if export_model:
            try:
                self.buffer.save(self.checkpoints.checkpoint_path.with_name("replay_buffer.npz"))
            except Exception as exc:
                logger.exception("Could not save replay buffer")
                errors.append(f"replay buffer: {exc}")
            try:
                self.checkpoints.save_model(
                    policy_network=self.agent.policy_network,
                    trained_episodes=stats_view.total_episodes,
                    action_masking=self.agent.action_masking,
                    state_encoder=state_encoder,
                )
                model_saved = True
            except Exception as exc:
                logger.exception("Could not export model")
                errors.append(f"model: {exc}")
        return ("; ".join(errors) if errors else None), checkpoint_saved, model_saved

    def _emit(
        self,
        callback: Optional[ProgressCallback],
        *,
        target_episodes: int,
        completed: int,
        started_at: float,
        recent: Deque[int],
        run_steps: int,
        run_score_sum: int,
        run_best: int,
        last_score: int,
        last_loss: float,
        last_reward: float,
        last_epsilon: float,
        last_episode: Optional[Dict[str, Any]],
        persistence_error: Optional[str],
        status: str,
    ) -> None:
        if callback is None:
            return
        stats = self.store.snapshot()
        elapsed = max(time.perf_counter() - started_at, 1e-9)
        progress: Dict[str, Any] = {
            "status": status,
            "run_id": self.run_id,
            "episodes_completed": completed,
            "episodes_target": target_episodes,
            "total_episodes": stats.total_episodes,
            "avg_score": stats.avg_score,
            "best_score": stats.best_score,
            "epsilon": last_epsilon,
            "last_score": last_score,
            "last_loss": last_loss,
            "last_reward": last_reward,
            "run_steps": run_steps,
            "run_avg_score": (run_score_sum / completed) if completed else 0.0,
            "run_best_score": run_best,
            "total_training_steps": stats.total_steps,
            "speed_steps_per_sec": run_steps / elapsed,
            "speed_episodes_per_min": completed / elapsed * 60.0,
            "duration_s": elapsed,
            "buffer_size": len(self.buffer),
            "buffer_capacity": self.buffer.capacity,
            "updates": self.agent.updates,
            "checkpoint_interval": int(self.settings.training.checkpoint_interval),
            "recent_scores": list(recent),
            "persistence_error": persistence_error,
            "last_episode": last_episode,
        }
        try:
            callback(progress)
        except Exception:  # a broken UI callback must never kill training
            logger.exception("Progress callback failed")


# --------------------------------------------------------------------------- #
# Session factories
# --------------------------------------------------------------------------- #
def _copy_settings(settings: Settings) -> Settings:
    copied = Settings.from_dict(settings.to_dict())
    copied.validate()
    return copied


def create_fresh_session(
    *,
    settings: Settings,
    store: StatisticsStore,
    checkpoints: CheckpointManager,
    device: Optional[str] = None,
    seed: Optional[int] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> TrainingSession:
    """Create a new session with freshly initialised networks (Start Training)."""
    config = _copy_settings(settings)
    game_config = GameConfig()
    encoder = build_encoder(
        config.training.state_encoder, game_config.width, game_config.height
    )
    env = SnakeEnvironment(
        game_config=game_config,
        reward_config=config.reward,
        max_steps_without_food=config.training.max_steps_without_food,
        seed=seed,
        encoder=encoder,
    )
    architecture = make_architecture(encoder, config.training, ACTION_COUNT)
    agent = DQNAgent(
        env.state_dim,
        ACTION_COUNT,
        config.training,
        device=device,
        seed=seed,
        architecture=architecture,
        action_masking=True,
    )
    run_id = store.begin_training_run(config.training, config.reward)
    return TrainingSession(
        agent=agent,
        env=env,
        store=store,
        checkpoints=checkpoints,
        settings=config,
        run_id=run_id,
        progress_callback=progress_callback,
    )


def create_resume_session(
    *,
    settings: Settings,
    store: StatisticsStore,
    checkpoints: CheckpointManager,
    device: Optional[str] = None,
    seed: Optional[int] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> TrainingSession:
    """Rebuild a session from the latest checkpoint (Resume Training)."""
    config = _copy_settings(settings)
    payload = checkpoints.load_checkpoint()
    try:
        architecture = validate_architecture(payload.get("architecture"))
        game_config = GameConfig()
        encoder = encoder_for_architecture(
            architecture, game_config.width, game_config.height
        )
    except ValueError as exc:
        raise CheckpointError(f"Checkpoint state encoder is incompatible: {exc}") from exc
    if encoder.state_dim != architecture["state_dim"]:
        raise CheckpointError(
            "Checkpoint state encoder size does not match its architecture"
        )
    agent = DQNAgent.from_checkpoint(payload, config.training, device=device, seed=seed)
    agent.action_masking = True
    env = SnakeEnvironment(
        game_config=game_config,
        reward_config=config.reward,
        max_steps_without_food=config.training.max_steps_without_food,
        seed=seed,
        encoder=encoder,
    )
    run_id = store.prepare_resume(config.training, config.reward)
    resumed_from = int(payload.get("run_episode", 0))
    buffer = ReplayBuffer(config.training.replay_capacity, env.state_dim)
    buffer.load(checkpoints.checkpoint_path.with_name("replay_buffer.npz"))
    session = TrainingSession(
        agent=agent,
        env=env,
        store=store,
        checkpoints=checkpoints,
        settings=config,
        run_id=run_id,
        progress_callback=progress_callback,
        resumed_from_episode=resumed_from,
    )
    session.buffer = buffer
    return session


# --------------------------------------------------------------------------- #
# Background worker
# --------------------------------------------------------------------------- #
class TrainingWorker:
    """Runs a :class:`TrainingSession` in a daemon thread with a safe snapshot API."""

    def __init__(self, session: TrainingSession):
        self.session = session
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.summary: Optional[TrainingSummary] = None
        self.error: Optional[str] = None
        self._progress: Dict[str, Any] = {
            "status": "starting",
            "run_id": session.run_id,
            "episodes_completed": 0,
            "episodes_target": session.settings.training.episodes,
            "total_episodes": session.store.snapshot().total_episodes,
            "avg_score": session.store.snapshot().avg_score,
            "best_score": session.store.snapshot().best_score,
            "epsilon": session.agent.epsilon,
            "last_score": 0,
            "last_loss": 0.0,
            "last_reward": 0.0,
            "run_steps": 0,
            "run_avg_score": 0.0,
            "run_best_score": 0,
            "total_training_steps": session.store.snapshot().total_steps,
            "speed_steps_per_sec": 0.0,
            "speed_episodes_per_min": 0.0,
            "duration_s": 0.0,
            "buffer_size": len(session.buffer),
            "buffer_capacity": session.buffer.capacity,
            "updates": session.agent.updates,
            "checkpoint_interval": int(session.settings.training.checkpoint_interval),
            "recent_scores": [],
            "persistence_error": None,
            "last_episode": None,
        }

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Training worker is already running")
        self._thread = threading.Thread(
            target=self._run, name="dl-snake-training", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            summary = self.session.run(
                stop_event=self._stop_event, progress_callback=self._on_progress
            )
            with self._lock:
                self.summary = summary
                self._progress["status"] = "stopped" if summary.stopped else "completed"
                self._progress["episodes_completed"] = summary.episodes_completed
                self._progress["epsilon"] = summary.final_epsilon
                self._progress["duration_s"] = summary.duration_s
                self._progress["persistence_error"] = summary.persistence_error
                self._progress["running"] = False
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Training worker crashed")
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self._progress["status"] = "failed"
                self._progress["error"] = self.error
                self._progress["running"] = False

    def _on_progress(self, progress: Dict[str, Any]) -> None:
        with self._lock:
            self._progress = dict(progress)
            self._progress["recent_scores"] = list(progress.get("recent_scores", []))
            if self._stop_event.is_set():
                self._progress["status"] = "stopping"
            self._progress["running"] = True

    # ------------------------------------------------------------------ #
    def request_stop(self) -> None:
        """Ask the trainer to stop at the next episode boundary."""
        self._stop_event.set()
        with self._lock:
            if self._progress.get("status") in ("starting", "training"):
                self._progress["status"] = "stopping"

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            view = dict(self._progress)
            view["recent_scores"] = list(self._progress.get("recent_scores", []))
            view["error"] = self.error
            return view
