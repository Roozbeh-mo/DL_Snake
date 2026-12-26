"""Tests for training sessions, persistence and the background worker."""

from __future__ import annotations

import json
import threading
import time

import pytest
import torch

from ai.agent import DQNAgent
from ai.trainer import (
    TrainingSession,
    TrainingWorker,
    create_fresh_session,
    create_resume_session,
)
from config import Settings, TrainingConfig
from storage.checkpoint_manager import CheckpointManager
from storage.statistics_store import StatisticsStore


def _wait_until(predicate, timeout: float = 60.0, interval: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


def _make_env(tmp_path, settings: Settings):
    store = StatisticsStore(tmp_path / "data")
    checkpoints = CheckpointManager(tmp_path / "models")
    return settings, store, checkpoints


def _expected_cnn_architecture(neurons: int, hidden_layers: int = 1) -> dict:
    return {
        "state_dim": 800,
        "action_dim": 3,
        "hidden_layers": hidden_layers,
        "neurons": neurons,
        "network_type": "cnn",
        "grid_channels": 8,
        "grid_height": 10,
        "grid_width": 10,
        "conv_layers": 2,
        "conv_channels": 16,
    }


def test_new_training_features_are_enabled_by_default():
    config = TrainingConfig()
    assert config.state_encoder == "grid"
    assert config.double_dqn is True
    assert config.learning_rate_decay == pytest.approx(0.999)
    assert config.learning_rate_min == pytest.approx(5e-5)
    assert config.max_steps_without_food == 300
    config.validate()


def _history_record_keys():
    return {
        "episode", "run", "score", "steps", "epsilon", "avg_score",
        "best_score", "loss", "reward", "termination", "timestamp",
    }


# --------------------------------------------------------------------------- #
# Fresh training session
# --------------------------------------------------------------------------- #
def test_fresh_session_factories_and_full_run(tmp_path, tiny_settings):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    session = create_fresh_session(
        settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=21
    )
    assert isinstance(session, TrainingSession)
    assert session.run_id == 1
    assert session.agent.epsilon == pytest.approx(1.0)
    assert session.agent.architecture == _expected_cnn_architecture(16)
    assert session.agent.optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
    assert session.settings is not settings, "sessions work on a defensive copy of settings"
    assert store.snapshot().training_runs == 1

    progress = []
    summary = session.run(progress_callback=progress.append)

    assert summary.run_id == 1
    assert summary.episodes_completed == 6 and summary.episodes_target == 6
    assert summary.stopped is False
    assert summary.persistence_error is None
    assert summary.checkpoint_saved is True and summary.model_exported is True
    assert summary.duration_s >= 0
    expected_epsilon = max(0.05, 1.0 * 0.8**6)
    assert summary.final_epsilon == pytest.approx(expected_epsilon)
    assert session.agent.epsilon == pytest.approx(expected_epsilon)

    stats = store.snapshot()
    history = store.history_snapshot()
    assert len(history) == 6
    assert stats.total_episodes == 6
    assert stats.total_steps == sum(record["steps"] for record in history) == summary.steps
    assert stats.total_apples == sum(record["score"] for record in history) == summary.apples
    assert stats.best_score == max(record["score"] for record in history) == summary.best_score
    assert stats.avg_score == pytest.approx(summary.mean_score)
    assert stats.avg_survival_steps == pytest.approx(summary.steps / 6)
    assert stats.epsilon == pytest.approx(expected_epsilon)
    assert stats.training_runs == 1
    assert stats.training_config["neurons"] == 16
    assert stats.reward_config["food_reward"] == 10.0
    assert stats.total_wins + stats.total_losses + stats.total_timeouts == 6

    assert [record["episode"] for record in history] == [1, 2, 3, 4, 5, 6]
    assert [record["run"] for record in history] == [1] * 6
    epsilons = [record["epsilon"] for record in history]
    assert epsilons == pytest.approx([0.8, 0.64, 0.512, 0.4096, 0.32768, 0.262144])
    assert sorted(epsilons, reverse=True) == epsilons
    for index, record in enumerate(history):
        assert set(record) == _history_record_keys()
        assert record["termination"] in {"win", "collision", "timeout"}
        assert record["steps"] >= 1
        assert record["score"] >= 0
        assert record["best_score"] == max(r["score"] for r in history[: index + 1])
        assert record["avg_score"] == pytest.approx(
            sum(r["score"] for r in history[: index + 1]) / (index + 1), abs=1e-4
        )
        assert isinstance(record["timestamp"], str)

    # Files on disk are consistent with what was returned.
    stats_json = json.loads((tmp_path / "data" / "statistics.json").read_text(encoding="utf-8"))
    assert stats_json["total_episodes"] == 6
    assert stats_json["best_score"] == summary.best_score
    history_json = json.loads((tmp_path / "data" / "training_history.json").read_text(encoding="utf-8"))
    assert len(history_json["records"]) == 6
    assert checkpoints.has_checkpoint() and checkpoints.has_model()
    checkpoint = checkpoints.load_checkpoint()
    assert checkpoint["trained_episodes"] == 6 and checkpoint["run_episode"] == 6
    assert checkpoint["epsilon"] == pytest.approx(expected_epsilon)
    assert checkpoint["training_config"]["neurons"] == 16
    model = checkpoints.load_model()
    assert model["trained_episodes"] == 6

    # Progress snapshots.
    assert len(progress) == 6
    assert [item["episodes_completed"] for item in progress] == [1, 2, 3, 4, 5, 6]
    last = progress[-1]
    assert last["status"] == "training"
    assert last["run_id"] == 1 and last["episodes_target"] == 6
    assert last["total_episodes"] == 6 and last["run_steps"] == summary.steps
    assert last["epsilon"] == pytest.approx(expected_epsilon)
    assert last["checkpoint_interval"] == 3
    assert last["buffer_capacity"] == 200 and 0 < last["buffer_size"] <= 200
    assert last["updates"] > 0, "agent should have learned once the warmup was reached"
    assert last["speed_steps_per_sec"] > 0 and last["duration_s"] > 0
    assert len(last["recent_scores"]) == 6
    assert last["last_episode"]["episode"] == 6
    assert last["run_avg_score"] == pytest.approx(summary.mean_score)
    assert last["run_best_score"] == summary.best_score
    assert last["total_training_steps"] == summary.steps
    assert last["persistence_error"] is None
    # Checkpoint is written every `checkpoint_interval` episodes and at the end.
    assert progress[2]["last_episode"]["episode"] == 3


def test_training_updates_weights_and_learns_from_experience(tmp_path, tiny_settings):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    session = create_fresh_session(settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=3)
    before = {k: v.clone() for k, v in session.agent.policy_network.state_dict().items()}
    summary = session.run()
    assert summary.checkpoint_saved
    assert session.agent.updates > 0
    assert len(session.buffer) == summary.steps or len(session.buffer) == session.buffer.capacity
    changed = any(
        not session.agent.policy_network.state_dict()[k].equal(before[k]) for k in before
    )
    assert changed, "training must update the policy network weights"


def test_best_model_is_kept_on_fresh_run_until_score_beats_record(tmp_path, tiny_settings):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    settings.training.episodes = 4
    settings.training.learning_starts = 2_000_000  # no updates: deterministic episodes
    seed = 6

    # Reference run gives deterministic per-episode scores for this seed.
    probe = create_fresh_session(
        settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=seed
    )
    probe.run()
    scores = [record["score"] for record in store.history_snapshot()]
    best = max(scores)
    assert best > 0

    # Pretend an earlier, stronger run saved the best model.
    checkpoints.best_model_path.unlink()
    other = DQNAgent(
        probe.agent.state_dim,
        3,
        settings.training,
        device="cpu",
        seed=999,
        architecture=probe.agent.architecture,
    )
    checkpoints.save_best_model(
        policy_network=other.policy_network,
        trained_episodes=99,
        best_score=best,
        best_episode=99,
        run_id=99,
        action_masking=True,
    )
    saved = checkpoints.load_best_model()
    saved_weights = {key: value.clone() for key, value in saved["state_dict"].items()}

    # A fresh run that only ties the record must not overwrite the file.
    fresh = create_fresh_session(
        settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=seed
    )
    fresh.run()
    after = checkpoints.load_best_model()
    assert after["best_score"] == best
    assert after["run_id"] == 99 and after["trained_episodes"] == 99
    assert after["best_episode"] == 99
    assert all(torch.equal(after["state_dict"][key], saved_weights[key]) for key in saved_weights)
    assert all(
        record["score"] <= best
        for record in store.history_snapshot()
        if record["run"] == fresh.run_id
    )

    # With a lower stored record, the first strictly better episode replaces it.
    checkpoints.save_best_model(
        policy_network=other.policy_network,
        trained_episodes=50,
        best_score=best - 1,
        best_episode=50,
        run_id=98,
        action_masking=True,
    )
    stronger = create_fresh_session(
        settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=seed
    )
    stronger.run()
    updated = checkpoints.load_best_model()
    assert updated["best_score"] == best
    assert updated["run_id"] == stronger.run_id
    run_records = [
        record for record in store.history_snapshot() if record["run"] == stronger.run_id
    ]
    first_best = next(record for record in run_records if record["score"] == best)
    assert updated["trained_episodes"] == first_best["episode"]
    assert updated["best_episode"] == first_best["episode"]
    assert any(
        not torch.equal(updated["state_dict"][key], saved_weights[key])
        for key in saved_weights
    )


def test_custom_reward_and_hyperparameters_are_used(tmp_path, tiny_settings):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    settings.training.episodes = 2
    settings.training.learning_starts = 2_000_000  # warmup never reached -> no gradient updates
    settings.training.learning_rate = 0.004
    settings.training.gamma = 0.9
    settings.reward.food_reward = 3.25
    session = create_fresh_session(settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=5)
    assert session.agent.optimizer.param_groups[0]["lr"] == pytest.approx(0.004)
    assert session.agent.config.gamma == pytest.approx(0.9)
    summary = session.run()
    assert summary.episodes_completed == 2
    assert session.agent.updates == 0, "no learning before learning_starts transitions"
    stats = store.snapshot()
    assert stats.reward_config["food_reward"] == 3.25
    assert stats.training_config["learning_rate"] == 0.004
    assert summary.checkpoint_saved and summary.model_exported


# --------------------------------------------------------------------------- #
# Resume
# --------------------------------------------------------------------------- #
def test_resume_restores_checkpoint_and_continues_run(tmp_path, tiny_settings):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    first = create_fresh_session(settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=21)
    first_summary = first.run()
    assert first_summary.episodes_completed == 6
    saved_epsilon = first.agent.epsilon
    saved_updates = first.agent.updates
    saved_lr = float(first.agent.optimizer.param_groups[0]["lr"])
    checkpoint = checkpoints.load_checkpoint()
    saved_trained = checkpoint["trained_episodes"]
    probe = first.env.reset(seed=777)
    reference = DQNAgent.from_checkpoint(checkpoint, settings.training, device="cpu")
    reference_q = reference.q_values(probe)
    history_before = store.history_snapshot()

    resume_settings = Settings.from_dict(settings.to_dict())
    resume_settings.training.episodes = 3
    resume_settings.training.learning_rate = 0.002
    resume_settings.training.neurons = 64  # current settings differ; checkpoint architecture wins
    resume = create_resume_session(
        settings=resume_settings, store=store, checkpoints=checkpoints, device="cpu", seed=22
    )
    assert resume.run_id == 1
    assert resume.resumed_from_episode == 6
    assert resume.agent.architecture == _expected_cnn_architecture(16)
    assert resume.agent.epsilon == pytest.approx(saved_epsilon)
    assert resume.agent.updates == saved_updates
    # With decay enabled, resume keeps the saved (decayed) rate, clamped to
    # [learning_rate_min, learning_rate].
    expected_resume_lr = max(
        resume_settings.training.learning_rate_min,
        min(resume_settings.training.learning_rate, saved_lr),
    )
    assert all(
        group["lr"] == pytest.approx(expected_resume_lr)
        for group in resume.agent.optimizer.param_groups
    )
    assert reference_q == pytest.approx(resume.agent.q_values(probe), abs=1e-6)

    progress = []
    summary = resume.run(progress_callback=progress.append)
    assert summary.run_id == 1
    assert summary.episodes_completed == 3 and summary.episodes_target == 3
    assert summary.stopped is False
    expected_epsilon = max(0.05, saved_epsilon * 0.8**3)
    assert summary.final_epsilon == pytest.approx(expected_epsilon)
    assert summary.checkpoint_saved and summary.model_exported
    assert resume.agent.updates > saved_updates

    stats = store.snapshot()
    history = store.history_snapshot()
    assert stats.total_episodes == 9
    assert stats.training_runs == 1, "resuming continues the same training run"
    assert len(history) == 9
    assert history[:6] == history_before
    assert [record["episode"] for record in history[6:]] == [7, 8, 9]
    assert [record["run"] for record in history[6:]] == [1, 1, 1]
    assert [item["episodes_completed"] for item in progress] == [1, 2, 3]
    assert [item["last_episode"]["episode"] for item in progress] == [7, 8, 9]
    assert [item["total_episodes"] for item in progress] == [7, 8, 9]
    assert stats.epsilon == pytest.approx(expected_epsilon)

    checkpoint = checkpoints.load_checkpoint()
    assert checkpoint["trained_episodes"] == 9 and checkpoint["run_episode"] == 3
    assert checkpoint["updates"] == resume.agent.updates
    assert checkpoints.load_model()["trained_episodes"] == 9
    assert store.history_snapshot()[-1]["episode"] == 9

    # A new fresh session starts run #2 afterwards.
    s2 = Settings.from_dict(settings.to_dict())
    s2.training.episodes = 2
    second = create_fresh_session(settings=s2, store=store, checkpoints=checkpoints, device="cpu", seed=23)
    assert second.run_id == 2
    second.run()
    assert store.snapshot().training_runs == 2
    assert store.snapshot().total_episodes == 11
    assert [record["run"] for record in store.history_snapshot()[9:]] == [2, 2]

    # Resume without checkpoint raises a CheckpointError.
    empty_store = StatisticsStore(tmp_path / "empty_data")
    empty_checkpoints = CheckpointManager(tmp_path / "empty_models")
    from storage.checkpoint_manager import CheckpointError

    with pytest.raises(CheckpointError):
        create_resume_session(settings=settings, store=empty_store, checkpoints=empty_checkpoints, device="cpu")


# --------------------------------------------------------------------------- #
# Stopping & failures
# --------------------------------------------------------------------------- #
def test_preset_stop_event_completes_zero_episodes_and_writes_nothing(tmp_path, tiny_settings):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    session = create_fresh_session(settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=1)
    event = threading.Event()
    event.set()
    summary = session.run(stop_event=event)
    assert summary.stopped is True
    assert summary.episodes_completed == 0 and summary.episodes_target == 6
    assert summary.steps == 0 and summary.mean_score == 0.0 and summary.best_score == 0
    assert summary.checkpoint_saved is False and summary.model_exported is False
    assert summary.persistence_error is None
    assert store.snapshot().total_episodes == 0 and store.history_snapshot() == []
    assert not checkpoints.has_checkpoint() and not checkpoints.has_model()
    assert not (tmp_path / "data" / "statistics.json").exists()


def test_stop_after_two_episodes_persists_progress(tmp_path, tiny_settings):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    session = create_fresh_session(settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=1)
    event = threading.Event()

    def callback(progress):
        if progress["episodes_completed"] >= 2:
            event.set()

    summary = session.run(stop_event=event, progress_callback=callback)
    assert summary.stopped is True
    assert summary.episodes_completed == 2 and summary.episodes_target == 6
    assert summary.steps > 0
    assert summary.checkpoint_saved is True and summary.model_exported is True
    stats = store.snapshot()
    assert stats.total_episodes == 2
    assert checkpoints.load_checkpoint()["trained_episodes"] == 2
    assert checkpoints.load_checkpoint()["run_episode"] == 2
    assert checkpoints.load_model()["trained_episodes"] == 2
    assert len(store.history_snapshot()) == 2
    assert json.loads((tmp_path / "data" / "statistics.json").read_text(encoding="utf-8"))["total_episodes"] == 2


def test_statistics_save_failure_is_reported_but_training_continues(tmp_path, tiny_settings, monkeypatch):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    settings.training.episodes = 2
    session = create_fresh_session(settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=1)

    def broken_save():
        raise OSError("disk full")

    monkeypatch.setattr(store, "save_all", broken_save)
    summary = session.run()
    assert summary.episodes_completed == 2
    assert summary.persistence_error is not None and "statistics: disk full" in summary.persistence_error
    # Checkpoint and exported model are still written.
    assert summary.checkpoint_saved and summary.model_exported
    assert checkpoints.load_checkpoint()["trained_episodes"] == 2
    assert len(store.history_snapshot()) == 2
    assert not (tmp_path / "data" / "statistics.json").exists()


# --------------------------------------------------------------------------- #
# Background worker
# --------------------------------------------------------------------------- #
def test_training_worker_runs_in_background_and_reports_summary(tmp_path, tiny_settings):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    session = create_fresh_session(settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=4)
    worker = TrainingWorker(session)
    initial = worker.snapshot()
    assert initial["status"] == "starting"
    assert initial["episodes_completed"] == 0 and initial["episodes_target"] == 6
    assert initial["checkpoint_interval"] == 3
    assert "running" not in initial

    worker.start()
    assert _wait_until(lambda: not worker.is_running(), timeout=60.0)
    worker.join(timeout=5.0)
    snapshot = worker.snapshot()
    assert worker.error is None
    assert worker.summary is not None
    assert worker.summary.episodes_completed == 6 and not worker.summary.stopped
    assert snapshot["status"] == "completed"
    assert snapshot["running"] is False
    assert snapshot["episodes_completed"] == 6
    assert snapshot["total_episodes"] == 6
    assert snapshot["epsilon"] == pytest.approx(worker.summary.final_epsilon)
    assert snapshot["persistence_error"] is None
    assert isinstance(snapshot["recent_scores"], list) and len(snapshot["recent_scores"]) == 6
    assert checkpoints.has_model() and checkpoints.has_checkpoint()
    assert store.snapshot().total_episodes == 6


def test_training_worker_stop_and_double_start_guard(tmp_path, tiny_settings):
    settings, store, checkpoints = _make_env(tmp_path, tiny_settings)
    settings.training.episodes = 5000
    settings.training.neurons = 8
    settings.training.learning_starts = 2_000_000  # skip learning so each episode is fast
    settings.training.max_steps_without_food = 10
    settings.training.checkpoint_interval = 100_000  # max allowed; never reached by 5000 episodes
    session = create_fresh_session(settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=4)
    worker = TrainingWorker(session)
    worker.start()
    try:
        assert _wait_until(lambda: worker.snapshot()["episodes_completed"] >= 3, timeout=30.0)
        with pytest.raises(RuntimeError, match="already running"):
            worker.start()
        worker.request_stop()
        assert worker.stop_requested is True
        assert _wait_until(lambda: not worker.is_running(), timeout=30.0)
    finally:
        worker.request_stop()
        worker.join(timeout=15.0)

    snapshot = worker.snapshot()
    summary = worker.summary
    assert worker.error is None and summary is not None
    assert summary.stopped is True
    assert 3 <= summary.episodes_completed < 5000
    assert snapshot["status"] == "stopped"
    assert snapshot["running"] is False
    assert snapshot["episodes_completed"] == summary.episodes_completed
    assert store.snapshot().total_episodes == summary.episodes_completed
    assert len(store.history_snapshot()) == summary.episodes_completed
    assert checkpoints.has_checkpoint() and checkpoints.has_model()
    assert checkpoints.load_checkpoint()["trained_episodes"] == summary.episodes_completed
    # Zero gradient updates happened because learning never started.
    assert session.agent.updates == 0
