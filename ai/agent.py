"""Deep Q-Network agent: epsilon-greedy acting and Bellman updates."""

from __future__ import annotations

import random
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from config import TrainingConfig
from storage.checkpoint_manager import CheckpointError
from .action_mask import legal_action_mask_from_states
from .model import ArchitectureError, DQNetwork, build_network, validate_architecture
from .replay_buffer import ReplayBatch


def resolve_device(prefer_cuda: bool = True) -> torch.device:
    """Automatically pick CUDA when available, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_label(device: torch.device) -> str:
    """Human-readable device name for the UI."""
    if device.type == "cuda":
        try:
            return f"CUDA · {torch.cuda.get_device_name(device)}"
        except Exception:  # pragma: no cover - driver quirks
            return "CUDA"
    return "CPU"


class DQNAgent:
    """Double-network DQN agent (online policy network + frozen target network).

    * Acting: epsilon-greedy over Q-values produced by the policy network.
    * Learning: one gradient step on the MSE between ``Q(s, a)`` and the
      bootstrapped Bellman target ``r + gamma * max_a' Q_target(s', a')``
      for non-terminal transitions.
    * Exploration: epsilon decays multiplicatively after every episode.
    * Target network: hard-copied from the policy network every
      ``target_update_freq`` gradient updates.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        training_config: TrainingConfig,
        device: Optional[str | torch.device] = None,
        seed: Optional[int] = None,
        architecture: Optional[Dict[str, Any]] = None,
        action_masking: bool = False,
    ):
        training_config.validate()
        self.config = training_config
        arch = validate_architecture(
            architecture
            or {
                "state_dim": int(state_dim),
                "action_dim": int(action_dim),
                "hidden_layers": training_config.hidden_layers,
                "neurons": training_config.neurons,
            }
        )
        self._architecture: Dict[str, Any] = arch
        self._is_cnn: bool = arch.get("network_type") == "cnn"
        self.device: torch.device = (
            torch.device(device) if device is not None else resolve_device()
        )
        if seed is not None:
            torch.manual_seed(seed)
        self._rng = random.Random(seed)

        self.policy_network: DQNetwork = build_network(arch).to(self.device)
        self.target_network: DQNetwork = build_network(arch).to(self.device)
        self.target_network.load_state_dict(self.policy_network.state_dict())
        self.target_network.eval()
        for parameter in self.target_network.parameters():
            parameter.requires_grad_(False)

        self.optimizer = torch.optim.Adam(
            self.policy_network.parameters(), lr=float(training_config.learning_rate)
        )
        self.loss_function = nn.MSELoss()
        self.epsilon: float = float(training_config.epsilon_start)
        self.updates: int = 0
        self.action_masking: bool = bool(action_masking)
        self.last_q_values: np.ndarray = np.zeros(arch["action_dim"], dtype=np.float64)

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def architecture(self) -> Dict[str, Any]:
        return dict(self._architecture)

    def _network_input(self, states: torch.Tensor) -> torch.Tensor:
        """Reshape flat observations to ``(batch, C, H, W)`` for CNN networks."""
        if not self._is_cnn:
            return states
        arch = self._architecture
        return states.reshape(
            states.shape[0],
            arch["grid_channels"],
            arch["grid_height"],
            arch["grid_width"],
        )

    @property
    def state_dim(self) -> int:
        return self._architecture["state_dim"]

    @property
    def action_dim(self) -> int:
        return self._architecture["action_dim"]

    @property
    def num_parameters(self) -> int:
        return self.policy_network.num_parameters

    @property
    def device_label(self) -> str:
        return device_label(self.device)

    # ------------------------------------------------------------------ #
    # Acting
    # ------------------------------------------------------------------ #
    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Return Q(s, .) for a single observation without tracking gradients."""
        self.policy_network.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(
                np.asarray(state, dtype=np.float32), device=self.device
            ).unsqueeze(0)
            values = self.policy_network(self._network_input(tensor)).squeeze(0).cpu().numpy()
        self.policy_network.train()
        self.last_q_values = np.asarray(values, dtype=np.float64).copy()
        return self.last_q_values.copy()

    def select_action(
        self,
        state: np.ndarray,
        *,
        epsilon: Optional[float] = None,
        greedy: bool = False,
    ) -> int:
        """Pick an action with epsilon-greedy exploration (or purely greedily).

        When ``action_masking`` is enabled, only actions that are safe on the
        next tick are considered; exploration also samples only legal actions.
        If all actions are illegal (forced dead end), selection falls back to
        the raw Q-values so the behaviour stays defined.
        """
        values = self.q_values(state)
        eps = self.epsilon if epsilon is None else float(epsilon)
        if self.action_masking:
            legal = legal_action_mask_from_states(state, self._architecture)
            if bool(np.any(legal)):
                if not greedy and self._rng.random() < eps:
                    choices = np.flatnonzero(legal)
                    return int(choices[self._rng.randrange(len(choices))])
                masked = np.where(legal, values, -np.inf)
                return int(np.argmax(masked))
            # Forced dead end: no legal action exists, use unmasked fallback.
        if not greedy and self._rng.random() < eps:
            return self._rng.randrange(self.action_dim)
        return int(np.argmax(values))

    def decay_epsilon(self) -> float:
        """Multiplicative epsilon decay, clamped to ``epsilon_min``."""
        self.epsilon = max(
            float(self.config.epsilon_min), self.epsilon * float(self.config.epsilon_decay)
        )
        return self.epsilon

    @property
    def learning_rate(self) -> float:
        """Current optimizer learning rate."""
        return float(self.optimizer.param_groups[0]["lr"])

    def decay_learning_rate(self) -> float:
        """Multiplicative per-episode learning-rate decay, clamped to the floor."""
        decay = float(self.config.learning_rate_decay)
        current = self.learning_rate
        if decay >= 1.0:
            return current
        floor = float(self.config.learning_rate_min)
        new_rate = max(floor, current * decay)
        for group in self.optimizer.param_groups:
            group["lr"] = new_rate
        return new_rate

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def update_target_network(self) -> None:
        """Hard update: copy policy weights into the target network."""
        self.target_network.load_state_dict(self.policy_network.state_dict())

    def learn(self, batch: ReplayBatch) -> float:
        """Perform one DQN gradient update and return the scalar loss."""
        states_raw = torch.as_tensor(batch.states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device)
        next_states_raw = torch.as_tensor(batch.next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch.dones, dtype=torch.float32, device=self.device)
        states = self._network_input(states_raw)
        next_states = self._network_input(next_states_raw)

        self.policy_network.train()
        predicted_q = self.policy_network(states).gather(1, actions).squeeze(1)

        # Bellman target: r + gamma * next_q * (1 - done).  With Double DQN
        # the online network picks the next action and the target network
        # evaluates it; otherwise the target network takes the max directly.
        double_dqn = bool(self.config.double_dqn)
        with torch.no_grad():
            next_q_target = self.target_network(next_states)
            next_q_online = self.policy_network(next_states) if double_dqn else next_q_target
            if self.action_masking:
                # Mask next-state illegal actions too, so targets do not
                # bootstrap through actions that would immediately die.
                if self._is_cnn:
                    legal_next = legal_action_mask_from_states(
                        batch.next_states, self._architecture
                    )
                    danger_next = torch.as_tensor(
                        ~legal_next, dtype=torch.bool, device=self.device
                    )
                else:
                    danger_next = next_states_raw[:, :3] >= 0.5
                legal_next = ~danger_next
                all_illegal = ~legal_next.any(dim=1)
                if double_dqn:
                    online_masked = next_q_online.masked_fill(danger_next, float("-inf"))
                    online_action = online_masked.argmax(dim=1)
                    raw_action = next_q_online.argmax(dim=1)
                    chosen = torch.where(all_illegal, raw_action, online_action)
                    next_q = next_q_target.gather(1, chosen.unsqueeze(1)).squeeze(1)
                else:
                    raw_max = next_q_target.max(dim=1).values
                    masked_max = next_q_target.masked_fill(danger_next, float("-inf")).max(dim=1).values
                    next_q = torch.where(all_illegal, raw_max, masked_max)
            else:
                if double_dqn:
                    online_action = next_q_online.argmax(dim=1, keepdim=True)
                    next_q = next_q_target.gather(1, online_action).squeeze(1)
                else:
                    next_q = next_q_target.max(dim=1).values
            targets = rewards + self.config.gamma * next_q * (1.0 - dones)

        loss = self.loss_function(predicted_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.updates += 1
        if self.updates % max(1, int(self.config.target_update_freq)) == 0:
            self.update_target_network()
        return float(loss.item())

    # ------------------------------------------------------------------ #
    # Loading helpers
    # ------------------------------------------------------------------ #
    @classmethod
    def from_checkpoint(
        cls,
        payload: Dict[str, Any],
        training_config: TrainingConfig,
        device: Optional[str | torch.device] = None,
        seed: Optional[int] = None,
    ) -> "DQNAgent":
        """Rebuild an agent (weights, target, optimizer, epsilon) from a checkpoint."""
        arch = _validated_architecture(payload)
        missing = [
            key
            for key in ("policy_state_dict", "target_state_dict", "optimizer_state_dict")
            if key not in payload
        ]
        if missing:
            raise CheckpointError(f"Checkpoint is missing fields: {', '.join(missing)}")
        masking = payload.get("action_masking", False)
        agent = cls(
            arch["state_dim"],
            arch["action_dim"],
            training_config,
            device=device,
            seed=seed,
            architecture=arch,
            action_masking=bool(masking) if isinstance(masking, bool) else False,
        )
        try:
            agent.policy_network.load_state_dict(payload["policy_state_dict"], strict=True)
            agent.target_network.load_state_dict(payload["target_state_dict"], strict=True)
        except (RuntimeError, KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"Checkpoint weights do not match the architecture: {exc}") from exc
        try:
            agent.optimizer.load_state_dict(payload["optimizer_state_dict"])
        except (ValueError, KeyError, TypeError, RuntimeError, IndexError) as exc:
            raise CheckpointError(f"Checkpoint optimizer state is incompatible: {exc}") from exc
        # The saved optimizer carries its old learning rate.  With decay
        # enabled, continue from the saved (decayed) rate; otherwise apply the
        # active setting as before.
        if float(training_config.learning_rate_decay) < 1.0:
            floor = float(training_config.learning_rate_min)
            cap = float(training_config.learning_rate)
            for group in agent.optimizer.param_groups:
                saved_lr = float(group.get("lr", cap))
                group["lr"] = max(floor, min(cap, saved_lr))
        else:
            for group in agent.optimizer.param_groups:
                group["lr"] = float(training_config.learning_rate)
        epsilon = payload.get("epsilon", training_config.epsilon_min)
        agent.epsilon = min(1.0, max(0.0, float(epsilon)))
        updates = payload.get("updates", 0)
        agent.updates = int(updates) if isinstance(updates, int) and not isinstance(updates, bool) else 0
        return agent

    @classmethod
    def from_model_payload(
        cls,
        payload: Dict[str, Any],
        training_config: TrainingConfig,
        device: Optional[str | torch.device] = None,
    ) -> "DQNAgent":
        """Build an inference agent from an exported model payload."""
        arch = _validated_architecture(payload)
        if "state_dict" not in payload:
            raise CheckpointError("Model file is missing its state_dict")
        masking = payload.get("action_masking", False)
        agent = cls(
            arch["state_dim"],
            arch["action_dim"],
            training_config,
            device=device,
            architecture=arch,
            action_masking=bool(masking) if isinstance(masking, bool) else False,
        )
        try:
            agent.policy_network.load_state_dict(payload["state_dict"], strict=True)
        except (RuntimeError, KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"Model weights do not match the architecture: {exc}") from exc
        agent.update_target_network()
        agent.epsilon = float(training_config.epsilon_min)
        return agent


def _validated_architecture(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return validate_architecture(payload.get("architecture"))
    except ArchitectureError as exc:
        raise CheckpointError(f"Incompatible architecture metadata: {exc}") from exc
