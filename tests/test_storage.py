"""Tests for configuration validation, JSON persistence, stats and checkpoints."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
import torch

from ai.agent import DQNAgent
from ai.model import DQNetwork
from ai.replay_buffer import ReplayBatch
from config import (
    ConfigError,
    GameConfig,
    PlaybackConfig,
    RewardConfig,
    Settings,
    TrainingConfig,
)
from storage.checkpoint_manager import (
    CHECKPOINT_FORMAT_VERSION,
    MODEL_FORMAT_VERSION,
    CheckpointError,
    CheckpointManager,
)
from storage.json_manager import atomic_write_json, load_settings, read_json, save_settings
from storage.statistics_store import ProjectStats, StatisticsStore


# --------------------------------------------------------------------------- #
# Configuration validation
# --------------------------------------------------------------------------- #
def test_default_settings_are_valid_and_serialisable():
    settings = Settings()
    settings.validate()
    payload = settings.to_dict()
    assert set(payload) == {"training", "reward", "playback"}
    assert payload["training"]["episodes"] == 400
    assert payload["reward"]["food_reward"] == 10.0
    assert payload["playback"]["live_speed"] == 8.0
    text = json.dumps(payload)
    assert Settings.from_dict(json.loads(text)) == settings
    assert GameConfig().to_dict() == {"width": 10, "height": 10}
    assert GameConfig().cell_count == 100


@pytest.mark.parametrize(
    "section, attr, value",
    [
        ("training", "episodes", 0),
        ("training", "learning_rate", 0.0),
        ("training", "learning_rate", 0.5),
        ("training", "gamma", 1.0),
        ("training", "gamma", 0.1),
        ("training", "epsilon_start", 1.5),
        ("training", "epsilon_min", -0.1),
        ("training", "epsilon_decay", 0.2),
        ("training", "target_update_freq", 0),
        ("training", "hidden_layers", 0),
        ("training", "hidden_layers", 6),
        ("training", "neurons", 4),
        ("training", "neurons", 4096),
        ("training", "replay_capacity", 50),
        ("training", "batch_size", 4),
        ("training", "learning_starts", -1),
        ("training", "max_steps_without_food", 9),
        ("training", "checkpoint_interval", 0),
        ("reward", "food_reward", -1.0),
        ("reward", "death_penalty", -0.1),
        ("reward", "step_penalty", 11.0),
        ("reward", "distance_reward", -0.5),
        ("reward", "repeat_penalty", 20.0),
        ("reward", "truncation_penalty", -5.0),
        ("reward", "win_reward", 5000.0),
        ("playback", "live_speed", 0.5),
        ("playback", "live_speed", 360.0),
        ("playback", "human_speed", 1.0),
        ("playback", "human_speed", 60.0),
    ],
)
def test_invalid_settings_are_rejected(section, attr, value):
    settings = Settings()
    setattr(getattr(settings, section), attr, value)
    with pytest.raises(ConfigError) as info:
        settings.validate()
    assert attr in str(info.value)


def test_cross_field_validation_rules():
    settings = Settings()
    settings.training.epsilon_start = 0.1
    settings.training.epsilon_min = 0.5
    with pytest.raises(ConfigError, match="epsilon_min"):
        settings.validate()

    settings = Settings()
    settings.training.replay_capacity = 100
    settings.training.batch_size = 128
    with pytest.raises(ConfigError, match="batch_size"):
        settings.validate()


def test_non_numeric_values_rejected():
    settings = Settings()
    settings.training.episodes = "many"  # type: ignore[assignment]
    with pytest.raises(ConfigError, match="episodes must be an integer"):
        settings.validate()
    settings = Settings()
    settings.playback.live_speed = float("nan")
    with pytest.raises(ConfigError):
        settings.validate()


def test_from_dict_recovers_from_garbage_and_partial_data():
    assert Settings.from_dict("not a dict") == Settings()  # type: ignore[arg-type]
    recovered = Settings.from_dict(
        {
            "training": {"episodes": "many", "neurons": None, "batch_size": True, "gamma": 0.9},
            "reward": "broken",
            "playback": {"live_speed": "fast", "human_speed": 12.0},
        }
    )
    assert recovered.training.episodes == 400
    assert recovered.training.neurons == 128
    assert recovered.training.batch_size == 64
    assert recovered.training.gamma == 0.9
    assert recovered.reward == RewardConfig()
    assert recovered.playback == PlaybackConfig(live_speed=8.0, human_speed=12.0)
    assert GameConfig.from_dict({"width": "x", "height": 7}) == GameConfig(width=10, height=7)


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def test_atomic_write_and_read_roundtrip(tmp_path):
    path = tmp_path / "sub" / "data.json"
    payload = {"name": "märble", "values": [1, 2.5, None, True, "unicode ✓"]}
    atomic_write_json(path, payload)
    assert path.exists()
    assert read_json(path) == payload
    atomic_write_json(path, {"replaced": 1})
    assert read_json(path) == {"replaced": 1}
    leftover = [p.name for p in path.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftover == []


def test_read_json_missing_and_corrupt(tmp_path):
    default = {"a": [1, 2]}
    assert read_json(tmp_path / "missing.json", default) == default
    # The default is deep-copied so callers cannot alias it.
    got = read_json(tmp_path / "missing.json", default)
    got["a"].append(3)
    assert default == {"a": [1, 2]}

    corrupt = tmp_path / "broken.json"
    corrupt.write_text("{definitely not json", encoding="utf-8")
    assert read_json(corrupt, default) == default
    assert not corrupt.exists(), "corrupt file should be moved aside"
    backup = tmp_path / "broken.json.corrupt"
    assert backup.exists() and "definitely not json" in backup.read_text(encoding="utf-8")

    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    assert read_json(binary, default) == default
    assert (tmp_path / "binary.json.corrupt").exists()


def test_settings_save_and_load(tmp_path):
    path = tmp_path / "settings.json"
    assert load_settings(path) == (Settings(), [])  # missing file -> defaults, no warning

    custom = Settings()
    custom.training.episodes = 12
    custom.training.neurons = 32
    custom.reward.food_reward = 7.5
    custom.playback.live_speed = 12.0
    save_settings(path, custom)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["training"]["episodes"] == 12

    loaded, warnings = load_settings(path)
    assert warnings == []
    assert loaded == custom

    # Invalid settings are never written.
    bad = Settings()
    bad.training.episodes = 0
    with pytest.raises(ConfigError):
        save_settings(tmp_path / "bad.json", bad)
    assert not (tmp_path / "bad.json").exists()


def test_load_settings_handles_corrupt_and_invalid_files(tmp_path):
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{oops", encoding="utf-8")
    loaded, warnings = load_settings(corrupt)
    assert loaded == Settings() and len(warnings) == 1
    assert (tmp_path / "corrupt.json.corrupt").exists()

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[1, 2, 3]", encoding="utf-8")
    loaded, warnings = load_settings(non_dict)
    assert loaded == Settings() and warnings and "invalid structure" in warnings[0]

    out_of_range = tmp_path / "range.json"
    out_of_range.write_text(json.dumps({"training": {"episodes": 0}}), encoding="utf-8")
    loaded, warnings = load_settings(out_of_range)
    assert loaded == Settings() and warnings and "rejected" in warnings[0]


# --------------------------------------------------------------------------- #
# Statistics store
# --------------------------------------------------------------------------- #
def _history_files(data_dir: pathlib.Path):
    return data_dir / "statistics.json", data_dir / "training_history.json"


def test_statistics_store_records_training(tmp_path):
    store = StatisticsStore(tmp_path)
    empty = store.snapshot()
    assert empty.total_episodes == 0 and empty.avg_score == 0.0
    assert empty.avg_survival_steps == 0.0 and empty.win_rate == 0.0

    config = TrainingConfig(neurons=8, hidden_layers=1, batch_size=8, replay_capacity=100, learning_starts=0)
    reward = RewardConfig(food_reward=4.0)
    assert store.begin_training_run(config, reward) == 1
    assert store.snapshot().training_runs == 1
    assert store.snapshot().training_config["neurons"] == 8
    assert store.snapshot().reward_config["food_reward"] == 4.0

    first = store.record_training_episode(
        run=1, score=2, steps=20, epsilon=0.9, loss=0.5, reward=12.3, lost=True
    )
    assert first["episode"] == 1 and first["run"] == 1 and first["termination"] == "collision"
    assert first["avg_score"] == 2.0 and first["best_score"] == 2
    assert set(first) == {
        "episode", "run", "score", "steps", "epsilon", "avg_score",
        "best_score", "loss", "reward", "termination", "timestamp",
    }

    second = store.record_training_episode(run=1, score=6, steps=40, epsilon=0.8, won=True, timeout=True)
    assert second["episode"] == 2 and second["termination"] == "win"  # win takes precedence
    third = store.record_training_episode(run=1, score=1, steps=15, epsilon=0.7, timeout=True)
    assert third["termination"] == "timeout"

    snapshot = store.snapshot()
    assert snapshot.total_episodes == 3
    assert snapshot.total_steps == 75
    assert snapshot.total_apples == 9
    assert snapshot.total_wins == 1 and snapshot.total_losses == 1 and snapshot.total_timeouts == 2
    assert snapshot.best_score == 6 and snapshot.last_score == 1
    assert snapshot.avg_score == pytest.approx(3.0)
    assert snapshot.avg_survival_steps == pytest.approx(25.0)
    assert snapshot.best_survival_steps == 40
    assert snapshot.win_rate == pytest.approx(1 / 3)
    assert snapshot.epsilon == pytest.approx(0.7)
    assert snapshot.last_training_at is not None and snapshot.last_updated is not None

    history = store.history_snapshot()
    assert [record["episode"] for record in history] == [1, 2, 3]
    assert [record["score"] for record in history] == [2, 6, 1]
    assert [record["best_score"] for record in history] == [2, 6, 6]
    assert [record["run"] for record in history] == [1, 1, 1]

    # Snapshots are defensive copies.
    snapshot.total_episodes = 999
    assert store.snapshot().total_episodes == 3
    history[0]["score"] = 999
    assert store.history_snapshot()[0]["score"] == 2


def test_statistics_store_persists_and_reloads(tmp_path):
    store = StatisticsStore(tmp_path)
    store.begin_training_run(TrainingConfig(), RewardConfig())
    store.record_training_episode(run=1, score=3, steps=30, epsilon=0.5, loss=0.25, reward=8.0, lost=True)
    store.record_training_episode(run=1, score=5, steps=50, epsilon=0.4, won=True)
    store.save_all()

    stats_path, history_path = _history_files(tmp_path)
    raw_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert raw_stats["total_episodes"] == 2 and raw_stats["schema_version"] == 1
    raw_history = json.loads(history_path.read_text(encoding="utf-8"))
    assert raw_history["schema_version"] == 1 and len(raw_history["records"]) == 2

    reloaded = StatisticsStore(tmp_path)
    snapshot = reloaded.snapshot()
    assert snapshot.total_episodes == 2 and snapshot.best_score == 5
    assert snapshot.total_wins == 1 and snapshot.total_losses == 1
    assert snapshot.training_runs == 1
    assert reloaded.history_snapshot() == store.history_snapshot()
    # A fresh store starts empty.
    fresh = StatisticsStore(tmp_path / "other")
    assert fresh.snapshot().total_episodes == 0 and fresh.history_snapshot() == []


def test_casual_episodes_only_touch_best_and_last(tmp_path):
    store = StatisticsStore(tmp_path)
    store.begin_training_run(TrainingConfig(), RewardConfig())
    store.record_training_episode(run=1, score=3, steps=30, epsilon=0.5, lost=True)
    before = store.snapshot()

    store.record_casual_episode(9)
    after = store.snapshot()
    assert after.best_score == 9 and after.last_score == 9
    assert after.total_episodes == before.total_episodes == 1
    assert after.total_steps == before.total_steps and after.score_sum == before.score_sum
    assert after.avg_score == before.avg_score
    assert store.history_snapshot()[0]["score"] == 3  # history untouched
    assert _history_files(tmp_path)[0].exists()

    store.record_casual_episode(2)
    after = store.snapshot()
    assert after.best_score == 9 and after.last_score == 2


def test_statistics_store_tolerates_corrupt_files(tmp_path):
    stats_path, history_path = _history_files(tmp_path)
    stats_path.write_text("not json at all", encoding="utf-8")
    history_path.write_text(json.dumps({"records": [{"episode": 1, "score": 4}, "junk", 42]}), encoding="utf-8")
    store = StatisticsStore(tmp_path)
    assert store.snapshot().total_episodes == 0
    assert store.history_snapshot() == [{"episode": 1, "score": 4}]
    assert (tmp_path / "statistics.json.corrupt").exists()

    # Garbage field types are replaced by safe defaults.
    stats_path.write_text(
        json.dumps(
            {
                "total_episodes": "many",
                "best_score": -5,
                "epsilon": 7.5,
                "total_wins": True,
                "last_training_at": 123,
                "total_steps": 12.9,
            }
        ),
        encoding="utf-8",
    )
    history_path.write_text("[1, 2, 3]", encoding="utf-8")
    store = StatisticsStore(tmp_path)
    snapshot = store.snapshot()
    assert snapshot.total_episodes == 0
    assert snapshot.best_score == 0
    assert snapshot.epsilon == 1.0
    assert snapshot.total_wins == 0
    assert snapshot.last_training_at is None
    assert snapshot.total_steps == 12
    assert store.history_snapshot() == []

    history_path.write_text(json.dumps({"records": "nope"}), encoding="utf-8")
    assert StatisticsStore(tmp_path).history_snapshot() == []


def test_prepare_resume_keeps_run_id(tmp_path):
    store = StatisticsStore(tmp_path)
    assert store.prepare_resume(TrainingConfig(), RewardConfig()) == 1
    assert store.snapshot().training_runs == 1
    assert store.begin_training_run(TrainingConfig(), RewardConfig()) == 2
    assert store.prepare_resume(TrainingConfig(gamma=0.9), RewardConfig()) == 2
    assert store.snapshot().training_runs == 2
    assert store.snapshot().training_config["gamma"] == 0.9


def test_project_stats_from_dict_roundtrip_and_properties():
    stats = ProjectStats()
    stats.record_training_episode(score=4, steps=25, epsilon=0.3, won=True)
    stats.record_casual_episode(7)
    restored = ProjectStats.from_dict(stats.to_dict())
    assert restored == stats
    assert ProjectStats.from_dict({"total_episodes": 4, "score_sum": 10}).avg_score == pytest.approx(2.5)
    assert ProjectStats().win_rate == 0.0 and ProjectStats().loss_rate == 0.0


# --------------------------------------------------------------------------- #
# Checkpoint manager
# --------------------------------------------------------------------------- #
def _tiny_config(**overrides) -> TrainingConfig:
    values = dict(
        neurons=8,
        hidden_layers=1,
        batch_size=8,
        replay_capacity=100,
        learning_starts=0,
        target_update_freq=2,
        episodes=1,
        # Keep this helper on the legacy MLP layout to test old checkpoints.
        state_encoder="features",
        double_dqn=False,
        learning_rate_decay=1.0,
        learning_rate_min=1e-5,
    )
    values.update(overrides)
    config = TrainingConfig(**values)
    config.validate()
    return config


def _batch(state_dim: int = 18, rng: np.random.Generator | None = None) -> ReplayBatch:
    rng = rng or np.random.default_rng(0)
    return ReplayBatch(
        states=rng.normal(size=(4, state_dim)).astype(np.float32),
        actions=rng.integers(0, 3, size=4).astype(np.int64),
        rewards=rng.normal(size=4).astype(np.float32),
        next_states=rng.normal(size=(4, state_dim)).astype(np.float32),
        dones=np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
    )


def _trained_agent(config: TrainingConfig | None = None) -> DQNAgent:
    config = config or _tiny_config()
    agent = DQNAgent(18, 3, config, device="cpu", seed=3)
    rng = np.random.default_rng(1)
    for _ in range(3):  # 3 updates with target_update_freq=2 -> target differs from policy
        agent.learn(_batch(rng=rng))
    agent.epsilon = 0.37
    return agent


def _save_checkpoint(manager: CheckpointManager, agent: DQNAgent, config: TrainingConfig | None = None) -> None:
    manager.save_checkpoint(
        policy_network=agent.policy_network,
        target_network=agent.target_network,
        optimizer=agent.optimizer,
        epsilon=agent.epsilon,
        updates=agent.updates,
        run_episode=12,
        trained_episodes=120,
        training_config=config or _tiny_config(),
        reward_config=RewardConfig(),
    )


def test_checkpoint_save_load_and_restore_state(tmp_path):
    manager = CheckpointManager(tmp_path / "models")
    assert not manager.has_checkpoint() and not manager.has_model()
    assert manager.trained_episodes_hint() == 0

    config = _tiny_config()
    agent = _trained_agent(config)
    _save_checkpoint(manager, agent, config)

    assert manager.has_checkpoint()
    assert not manager.has_model()
    assert not [p for p in (tmp_path / "models" / "checkpoints").iterdir() if p.name.endswith(".tmp")]

    payload = manager.load_checkpoint()
    assert payload["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert payload["model_version"] == "1.0"
    assert payload["architecture"] == {"state_dim": 18, "action_dim": 3, "hidden_layers": 1, "neurons": 8}
    assert payload["epsilon"] == pytest.approx(0.37)
    assert payload["updates"] == 3
    assert payload["run_episode"] == 12 and payload["trained_episodes"] == 120
    assert payload["training_config"]["neurons"] == 8
    assert payload["reward_config"]["food_reward"] == 10.0
    assert "saved_at" in payload
    assert manager.trained_episodes_hint() == 120

    # Resume with a different active config: architecture comes from the file,
    # the learning rate comes from the current settings, epsilon/updates are restored.
    resume_config = _tiny_config(learning_rate=0.005, neurons=32, hidden_layers=2, gamma=0.9)
    restored = DQNAgent.from_checkpoint(payload, resume_config, device="cpu")
    assert restored.architecture == {"state_dim": 18, "action_dim": 3, "hidden_layers": 1, "neurons": 8}
    assert restored.epsilon == pytest.approx(0.37)
    assert restored.updates == 3
    assert restored.config.gamma == 0.9
    assert all(group["lr"] == pytest.approx(0.005) for group in restored.optimizer.param_groups)

    probe = np.random.default_rng(9).normal(size=(5, 18)).astype(np.float32)
    with torch.no_grad():
        original_q = agent.policy_network(torch.as_tensor(probe)).numpy()
        restored_q = restored.policy_network(torch.as_tensor(probe)).numpy()
        original_target = agent.target_network(torch.as_tensor(probe)).numpy()
        restored_target = restored.target_network(torch.as_tensor(probe)).numpy()
    assert np.allclose(original_q, restored_q, atol=1e-6)
    assert np.allclose(original_target, restored_target, atol=1e-6)
    # Target and policy were intentionally left different by the third update.
    assert not np.allclose(original_q, original_target, atol=1e-6)

    # Adam moments (exp_avg) survive the round-trip.
    original_state = agent.optimizer.state_dict()["state"]
    restored_state = restored.optimizer.state_dict()["state"]
    assert set(original_state) == set(restored_state)
    for param_id, original in original_state.items():
        for key in ("step", "exp_avg", "exp_avg_sq"):
            if isinstance(original[key], torch.Tensor):
                assert torch.allclose(original[key].cpu(), restored_state[param_id][key].cpu())
            else:
                assert original[key] == restored_state[param_id][key]


def test_model_save_load_and_inference_payload(tmp_path):
    manager = CheckpointManager(tmp_path / "models")
    config = _tiny_config()
    agent = _trained_agent(config)
    manager.save_model(policy_network=agent.policy_network, trained_episodes=42)
    assert manager.has_model() and not manager.has_checkpoint()
    assert manager.trained_episodes_hint() == 42
    assert not [p for p in (tmp_path / "models").iterdir() if p.name.endswith(".tmp")]

    payload = manager.load_model()
    assert payload["format_version"] == MODEL_FORMAT_VERSION
    assert payload["model_version"] == "1.0"
    assert payload["trained_episodes"] == 42
    assert payload["architecture"] == {"state_dim": 18, "action_dim": 3, "hidden_layers": 1, "neurons": 8}
    assert set(payload) == {
        "format_version", "model_version", "architecture", "state_dict", "trained_episodes", "saved_at"
    }

    frozen_config = _tiny_config(neurons=64, hidden_layers=3, epsilon_min=0.02)
    inference = DQNAgent.from_model_payload(payload, frozen_config, device="cpu")
    assert inference.architecture == payload["architecture"]
    assert inference.epsilon == pytest.approx(0.02)
    probe = np.random.default_rng(4).normal(size=(3, 18)).astype(np.float32)
    with torch.no_grad():
        expected = agent.policy_network(torch.as_tensor(probe)).numpy()
        actual = inference.policy_network(torch.as_tensor(probe)).numpy()
        target = inference.target_network(torch.as_tensor(probe)).numpy()
    assert np.allclose(expected, actual, atol=1e-6)
    assert np.allclose(actual, target, atol=1e-6)  # target synced for inference


def test_checkpoint_validation_errors(tmp_path):
    manager = CheckpointManager(tmp_path / "models")
    with pytest.raises(CheckpointError):
        manager.load_checkpoint()
    with pytest.raises(CheckpointError):
        manager.load_model()

    config = _tiny_config()
    agent = _trained_agent(config)
    _save_checkpoint(manager, agent, config)
    good = manager.load_checkpoint()

    def write(payload):
        torch.save(payload, manager.checkpoint_path)

    # Wrong model version.
    bad = dict(good, model_version="9.9")
    write(bad)
    with pytest.raises(CheckpointError, match="Incompatible model version"):
        manager.load_checkpoint()

    # Unsupported format version.
    write(dict(good, format_version=99))
    with pytest.raises(CheckpointError, match="Unsupported checkpoint format version"):
        manager.load_checkpoint()

    # Missing required field.
    missing = dict(good)
    del missing["optimizer_state_dict"]
    write(missing)
    with pytest.raises(CheckpointError, match="missing fields"):
        manager.load_checkpoint()

    # Invalid architecture metadata.
    write(dict(good, architecture={"state_dim": 18, "action_dim": 3, "hidden_layers": 0, "neurons": 8}))
    with pytest.raises(CheckpointError, match="Incompatible architecture"):
        manager.load_checkpoint()

    # Invalid scalar fields.
    write(dict(good, epsilon="high"))
    with pytest.raises(CheckpointError, match="epsilon"):
        manager.load_checkpoint()
    write(dict(good, updates=-1))
    with pytest.raises(CheckpointError, match="updates"):
        manager.load_checkpoint()

    # Wrong payload type.
    torch.save([1, 2, 3], manager.checkpoint_path)
    with pytest.raises(CheckpointError, match="invalid structure"):
        manager.load_checkpoint()


def test_checkpoint_weight_mismatch_rejected_on_load(tmp_path):
    manager = CheckpointManager(tmp_path / "models")
    config = _tiny_config()
    agent = _trained_agent(config)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_version": "1.0",
        "architecture": {"state_dim": 18, "action_dim": 3, "hidden_layers": 1, "neurons": 8},
        "policy_state_dict": DQNetwork(18, 3, hidden_layers=1, neurons=16).state_dict(),
        "target_state_dict": agent.target_network.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "epsilon": 0.1,
        "updates": 1,
        "run_episode": 1,
        "trained_episodes": 1,
    }
    with pytest.raises(CheckpointError, match="do not match"):
        DQNAgent.from_checkpoint(payload, config, device="cpu")

    model_payload = {
        "architecture": {"state_dim": 18, "action_dim": 3, "hidden_layers": 1, "neurons": 8},
        "state_dict": DQNetwork(18, 3, hidden_layers=1, neurons=16).state_dict(),
    }
    with pytest.raises(CheckpointError, match="do not match"):
        DQNAgent.from_model_payload(model_payload, config, device="cpu")

    bad_arch = dict(model_payload, architecture="nope")
    with pytest.raises(CheckpointError, match="architecture"):
        DQNAgent.from_model_payload(bad_arch, config, device="cpu")


def test_corrupt_and_truncated_checkpoint_files_raise_concise_errors(tmp_path):
    manager = CheckpointManager(tmp_path / "models")
    config = _tiny_config()
    agent = _trained_agent(config)
    _save_checkpoint(manager, agent, config)
    manager.save_model(policy_network=agent.policy_network, trained_episodes=7)

    data = manager.checkpoint_path.read_bytes()
    manager.checkpoint_path.write_bytes(data[: len(data) // 2])
    with pytest.raises(CheckpointError) as info:
        manager.load_checkpoint()
    message = str(info.value)
    assert "dqn_checkpoint.pt" in message
    assert len(message) < 200, "error messages should stay concise for the UI status line"

    manager.checkpoint_path.write_bytes(b"not a torch archive")
    with pytest.raises(CheckpointError, match="corrupt"):
        manager.load_checkpoint()

    manager.model_path.write_bytes(b"garbage")
    with pytest.raises(CheckpointError, match="corrupt"):
        manager.load_model()

    # trained_episodes_hint never raises on corrupt files.
    assert manager.trained_episodes_hint() == 0


def test_trained_episodes_hint_prefers_model_then_checkpoint(tmp_path):
    manager = CheckpointManager(tmp_path / "models")
    config = _tiny_config()
    agent = _trained_agent(config)
    _save_checkpoint(manager, agent, config)
    assert manager.trained_episodes_hint() == 120
    manager.save_model(policy_network=agent.policy_network, trained_episodes=7)
    assert manager.trained_episodes_hint() == 7
