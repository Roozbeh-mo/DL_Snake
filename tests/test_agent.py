"""Tests for the DQN network, replay buffer and agent learning rules."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ai.agent import DQNAgent, device_label, resolve_device
from ai.model import (
    MODEL_VERSION,
    ArchitectureError,
    DQNetwork,
    build_network,
    validate_architecture,
)
from ai.replay_buffer import ReplayBatch, ReplayBuffer
from config import TrainingConfig
from storage.checkpoint_manager import CheckpointError


def _config(**overrides) -> TrainingConfig:
    values = dict(
        neurons=8,
        hidden_layers=1,
        batch_size=8,
        replay_capacity=100,
        learning_starts=0,
        target_update_freq=500,
        episodes=1,
    )
    values.update(overrides)
    cfg = TrainingConfig(**values)
    cfg.validate()
    return cfg


def _agent(**overrides) -> DQNAgent:
    return DQNAgent(4, 3, _config(**overrides), device="cpu", seed=5)


# --------------------------------------------------------------------------- #
# Network & architecture
# --------------------------------------------------------------------------- #
def test_model_version_constant():
    assert MODEL_VERSION == "1.0"


def test_architecture_validation():
    valid = {"state_dim": 18, "action_dim": 3, "hidden_layers": 2, "neurons": 128}
    assert validate_architecture(valid) == valid
    assert validate_architecture({**valid, "extra": 1}) == valid  # extra keys ignored

    for bad in (
        None,
        [],
        {**valid, "state_dim": 0},
        {**valid, "action_dim": 0},
        {**valid, "hidden_layers": 0},
        {**valid, "hidden_layers": 6},
        {**valid, "neurons": 4},
        {**valid, "neurons": 4096},
        {**valid, "neurons": 16.0},
        {**valid, "neurons": True},
        {k: v for k, v in valid.items() if k != "neurons"},
    ):
        with pytest.raises(ArchitectureError):
            validate_architecture(bad)


def test_network_output_shape_and_parameter_count():
    net = build_network({"state_dim": 18, "action_dim": 3, "hidden_layers": 2, "neurons": 32})
    assert isinstance(net, DQNetwork)
    out = net(torch.zeros(5, 18))
    assert out.shape == (5, 3)
    # 18*32+32 + 32*32+32 + 32*3+3
    assert net.num_parameters == (18 * 32 + 32) + (32 * 32 + 32) + (32 * 3 + 3)
    assert net.architecture == {"state_dim": 18, "action_dim": 3, "hidden_layers": 2, "neurons": 32}


def test_network_rejects_invalid_constructor_arguments():
    with pytest.raises(ArchitectureError):
        DQNetwork(18, 3, hidden_layers=0, neurons=32)


# --------------------------------------------------------------------------- #
# Replay buffer
# --------------------------------------------------------------------------- #
def test_replay_buffer_stores_and_wraps():
    buffer = ReplayBuffer(capacity=5, state_dim=3, seed=0)
    assert len(buffer) == 0 and buffer.capacity == 5 and buffer.state_dim == 3
    with pytest.raises(ValueError):
        buffer.sample(1)
    for i in range(8):
        buffer.add(
            np.full(3, i, dtype=np.float32),
            i % 3,
            float(i),
            np.full(3, i + 100, dtype=np.float32),
            i % 2 == 0,
        )
    assert len(buffer) == 5  # capacity respected, oldest transitions overwritten
    with pytest.raises(ValueError, match="Not enough transitions"):
        buffer.sample(6)
    batch = buffer.sample(5)  # size == count: sampled with replacement among all 5
    assert isinstance(batch, ReplayBatch)
    assert batch.states.shape == (5, 3) and batch.states.dtype == np.float32
    assert batch.next_states.shape == (5, 3)
    assert batch.actions.dtype == np.int64 and batch.rewards.dtype == np.float32
    assert batch.dones.dtype == np.float32
    ids = batch.states[:, 0]
    assert set(ids.tolist()) <= {3.0, 4.0, 5.0, 6.0, 7.0}  # only the latest five remain
    assert np.allclose(batch.rewards, ids)
    assert np.allclose(batch.actions, (ids % 3))
    assert np.allclose(batch.next_states[:, 0], ids + 100)
    assert np.allclose(batch.dones, (ids % 2 == 0).astype(np.float32))
    # Returned arrays are copies, not views into the ring buffer.
    batch.states[:] = -1
    assert set(buffer.sample(5).states[:, 0].tolist()) <= {3.0, 4.0, 5.0, 6.0, 7.0}

    buffer.clear()
    assert len(buffer) == 0
    with pytest.raises(ValueError):
        buffer.sample(1)


def test_replay_buffer_validates_arguments():
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=0, state_dim=3)
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=10, state_dim=0)
    buffer = ReplayBuffer(capacity=10, state_dim=3)
    buffer.add(np.zeros(3), 0, 0.0, np.zeros(3), False)
    with pytest.raises(ValueError):
        buffer.sample(0)
    with pytest.raises(ValueError):
        buffer.sample(2)
    batch = buffer.sample(1)  # sampling with replacement is fine when size == batch
    assert batch.states.shape == (1, 3)


# --------------------------------------------------------------------------- #
# Acting / epsilon
# --------------------------------------------------------------------------- #
def test_greedy_action_is_argmax_of_q_values():
    agent = _agent()
    state = np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float32)
    expected = agent.q_values(state)
    assert expected.shape == (3,)
    assert np.allclose(agent.last_q_values, expected)
    for _ in range(5):
        assert agent.select_action(state, greedy=True) == int(np.argmax(expected))
        assert agent.select_action(state, epsilon=0.0) == int(np.argmax(expected))


def test_epsilon_greedy_explores_but_stays_in_action_space():
    agent = _agent()
    state = np.zeros(4, dtype=np.float32)
    calls = {agent.select_action(state, epsilon=1.0) for _ in range(60)}
    assert calls <= {0, 1, 2}
    assert len(calls) >= 2  # with epsilon=1 actions are random, not always the argmax
    greedy = int(np.argmax(agent.q_values(state)))
    assert calls != {greedy} or len(calls) >= 2


def test_epsilon_decay_is_multiplicative_and_clamped():
    cfg = _config(epsilon_start=1.0, epsilon_decay=0.5, epsilon_min=0.1)
    agent = DQNAgent(4, 3, cfg, device="cpu", seed=1)
    assert agent.epsilon == pytest.approx(1.0)
    seen = [agent.decay_epsilon() for _ in range(5)]
    assert seen == pytest.approx([0.5, 0.25, 0.125, 0.1, 0.1])


# --------------------------------------------------------------------------- #
# Learning
# --------------------------------------------------------------------------- #
def _batch(state, action, reward, next_state, done) -> ReplayBatch:
    return ReplayBatch(
        states=np.asarray([state], dtype=np.float32),
        actions=np.asarray([action], dtype=np.int64),
        rewards=np.asarray([reward], dtype=np.float32),
        next_states=np.asarray([next_state], dtype=np.float32),
        dones=np.asarray([done], dtype=np.float32),
    )


def test_learn_matches_bellman_target_for_terminal_transition():
    agent = _agent(gamma=0.95)
    state = np.array([0.2, -0.1, 0.4, 0.0], dtype=np.float32)
    next_state = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    predicted = agent.q_values(state)[1]
    loss = agent.learn(_batch(state, 1, 2.5, next_state, 1.0))
    # Terminal: target is exactly the reward, no bootstrapping.
    assert loss == pytest.approx((predicted - 2.5) ** 2, rel=1e-4, abs=1e-6)
    assert agent.updates == 1


def test_learn_matches_bellman_target_for_non_terminal_transition():
    agent = _agent(gamma=0.95)
    state = np.array([0.2, -0.1, 0.4, 0.0], dtype=np.float32)
    next_state = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    predicted = agent.q_values(state)[2]
    with torch.no_grad():
        next_max = float(agent.target_network(torch.as_tensor(next_state).unsqueeze(0)).max().item())
    expected_target = 1.25 + 0.95 * next_max
    loss = agent.learn(_batch(state, 2, 1.25, next_state, 0.0))
    assert loss == pytest.approx((predicted - expected_target) ** 2, rel=1e-4, abs=1e-6)


def test_learn_updates_policy_but_not_target_until_interval():
    agent = _agent(target_update_freq=2)
    rng = np.random.default_rng(0)
    state = rng.normal(size=4).astype(np.float32)
    policy_before = {k: v.clone() for k, v in agent.policy_network.state_dict().items()}
    target_before = {k: v.clone() for k, v in agent.target_network.state_dict().items()}

    agent.learn(_batch(state, 0, 1.0, state, 0.0))
    assert agent.updates == 1
    assert any(
        not torch.equal(agent.policy_network.state_dict()[k], policy_before[k]) for k in policy_before
    ), "gradient step must change policy weights"
    assert all(
        torch.equal(agent.target_network.state_dict()[k], target_before[k]) for k in target_before
    ), "target network must stay frozen between hard updates"

    agent.learn(_batch(state, 1, 1.0, state, 0.0))
    assert agent.updates == 2
    policy_now = agent.policy_network.state_dict()
    target_now = agent.target_network.state_dict()
    assert all(torch.equal(policy_now[k], target_now[k]) for k in policy_now), "hard update at interval"


def test_learn_accepts_full_replay_batch_from_buffer():
    agent = _agent()
    buffer = ReplayBuffer(capacity=50, state_dim=4, seed=2)
    rng = np.random.default_rng(2)
    for _ in range(20):
        buffer.add(rng.normal(size=4), int(rng.integers(0, 3)), 0.5, rng.normal(size=4), False)
    loss = agent.learn(buffer.sample(8))
    assert np.isfinite(loss)
    assert agent.updates == 1


# --------------------------------------------------------------------------- #
# Loading / device helpers
# --------------------------------------------------------------------------- #
def test_from_model_payload_rejects_bad_architecture():
    agent = _agent()
    payload = {"architecture": {"state_dim": 4, "action_dim": 3, "hidden_layers": 9, "neurons": 8}, "state_dict": {}}
    with pytest.raises(CheckpointError):
        DQNAgent.from_model_payload(payload, _config(), device="cpu")
    with pytest.raises(CheckpointError):
        DQNAgent.from_model_payload({"architecture": agent.architecture}, _config(), device="cpu")


def test_device_helpers():
    device = resolve_device()
    assert device.type in ("cpu", "cuda")
    assert resolve_device(prefer_cuda=False).type == "cpu"
    assert "CPU" in device_label(torch.device("cpu"))
    assert resolve_device(prefer_cuda=False) == torch.device("cpu")
    assert DQNAgent(4, 3, _config(), device="cpu").device_label == "CPU"


def test_agent_rejects_invalid_training_config():
    bad = TrainingConfig(batch_size=64, replay_capacity=10, neurons=8, hidden_layers=1)
    with pytest.raises(ValueError):
        DQNAgent(4, 3, bad, device="cpu")
