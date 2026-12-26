"""Atomic PyTorch checkpoint & inference-model storage with compatibility checks."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn

from ai.model import (
    MODEL_VERSION,
    ArchitectureError,
    validate_architecture,
)
from config import RewardConfig, TrainingConfig
from .statistics_store import now_iso

CHECKPOINT_FORMAT_VERSION = 1
MODEL_FORMAT_VERSION = 1

_CHECKPOINT_KEYS = (
    "format_version",
    "model_version",
    "architecture",
    "policy_state_dict",
    "target_state_dict",
    "optimizer_state_dict",
    "epsilon",
    "updates",
    "run_episode",
    "trained_episodes",
    "training_config",
    "reward_config",
    "saved_at",
)
_MODEL_KEYS = (
    "format_version",
    "model_version",
    "architecture",
    "state_dict",
    "trained_episodes",
    "saved_at",
)


class CheckpointError(RuntimeError):
    """Raised for missing, corrupt or incompatible checkpoint / model files."""


def _cpu_state_dict(network: nn.Module) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}


def _optimizer_state_dict(optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
    # Optimizer tensors are already on the policy device; move them to CPU so
    # checkpoints are portable between CPU and GPU machines.
    state = optimizer.state_dict()
    packed_state: Dict[Any, Dict[str, Any]] = {}
    for param_id, param_state in state.get("state", {}).items():
        packed_state[param_id] = {
            key: (value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value)
            for key, value in param_state.items()
        }
    packed_groups = []
    for group in state.get("param_groups", []):
        packed_groups.append(
            {
                key: (value.detach().cpu() if isinstance(value, torch.Tensor) else value)
                for key, value in group.items()
            }
        )
    return {"state": packed_state, "param_groups": packed_groups}


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - best effort cleanup
                pass


def _concise_error(exc: Exception) -> str:
    """Turn verbose torch / pickle errors into one readable line."""
    message = str(exc).strip()
    lowered = message.lower()
    markers = (
        "not in the zipfile format",
        "failed reading the zip file",
        "central directory",
        "invalid load key",
        "unpickling",
        "file is not a zip file",
    )
    if any(marker in lowered for marker in markers):
        return "file is corrupt or not a valid PyTorch archive"
    if "weights_only" in lowered or "weights only" in lowered:
        return "file contains data that cannot be loaded safely"
    first_line = message.splitlines()[0] if message else exc.__class__.__name__
    return first_line if len(first_line) <= 140 else first_line[:137] + "..."


def _read_torch_file(path: Path, kind: str) -> Dict[str, Any]:
    if not path.exists():
        raise CheckpointError(f"No {kind} found at {path}")
    try:
        # weights_only=True refuses arbitrary pickled objects; our payloads only
        # contain tensors, primitives and plain containers.
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # corrupt zip, truncated file, unsafe pickle, ...
        raise CheckpointError(f"Could not read {kind} {path.name}: {_concise_error(exc)}") from exc
    if not isinstance(payload, dict):
        raise CheckpointError(f"{kind.capitalize()} {path.name} has an invalid structure")
    return payload


def _validate_common(payload: Dict[str, Any], kind: str) -> None:
    if payload.get("model_version") != MODEL_VERSION:
        raise CheckpointError(
            f"Incompatible model version in {kind}: expected {MODEL_VERSION!r}, "
            f"found {payload.get('model_version')!r}"
        )
    try:
        payload["architecture"] = validate_architecture(payload.get("architecture"))
    except ArchitectureError as exc:
        raise CheckpointError(f"Incompatible architecture in {kind}: {exc}") from exc


class CheckpointManager:
    """Stores the latest training checkpoint and the exported inference model.

    Layout below ``models_dir``::

        models/dqn_model.pt                     <- inference weights (Save/Load Model)
        models/checkpoints/dqn_checkpoint.pt    <- full training state (Resume Training)
    """

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self.checkpoint_path = self.models_dir / "checkpoints" / "dqn_checkpoint.pt"
        self.model_path = self.models_dir / "dqn_model.pt"
        self.best_model_path = self.models_dir / "best_dqn_model.pt"

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def has_checkpoint(self) -> bool:
        return self.checkpoint_path.is_file()

    def has_model(self) -> bool:
        return self.model_path.is_file()

    def has_best_model(self) -> bool:
        return self.best_model_path.is_file()

    def trained_episodes_hint(self) -> int:
        """Best-effort trained-episode count without exposing tensor weights."""
        for path, keys in ((self.model_path, ("trained_episodes",)), (self.checkpoint_path, ("trained_episodes",))):
            if not path.is_file():
                continue
            try:
                payload = _read_torch_file(path, "model" if path == self.model_path else "checkpoint")
            except CheckpointError:
                continue
            value = payload.get(keys[0])
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return 0

    # ------------------------------------------------------------------ #
    # Training checkpoints
    # ------------------------------------------------------------------ #
    def save_checkpoint(
        self,
        *,
        policy_network: nn.Module,
        target_network: nn.Module,
        optimizer: torch.optim.Optimizer,
        epsilon: float,
        updates: int,
        run_episode: int,
        trained_episodes: int,
        training_config: TrainingConfig,
        reward_config: RewardConfig,
        action_masking: bool = False,
        state_encoder: str = "legacy",
    ) -> None:
        payload = {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "model_version": MODEL_VERSION,
            "architecture": validate_architecture(policy_network.architecture),
            "policy_state_dict": _cpu_state_dict(policy_network),
            "target_state_dict": _cpu_state_dict(target_network),
            "optimizer_state_dict": _optimizer_state_dict(optimizer),
            "epsilon": float(epsilon),
            "updates": int(updates),
            "run_episode": int(run_episode),
            "trained_episodes": int(trained_episodes),
            "training_config": training_config.to_dict(),
            "reward_config": reward_config.to_dict(),
            "saved_at": now_iso(),
        }
        if action_masking:
            payload["action_masking"] = True
        if state_encoder and state_encoder != "legacy":
            payload["state_encoder"] = str(state_encoder)
        _atomic_torch_save(payload, self.checkpoint_path)

    def load_checkpoint(self) -> Dict[str, Any]:
        """Load and structurally validate the training checkpoint payload."""
        payload = _read_torch_file(self.checkpoint_path, "checkpoint")
        missing = [key for key in _CHECKPOINT_KEYS if key not in payload]
        if missing:
            raise CheckpointError(f"Checkpoint is missing fields: {', '.join(missing)}")
        if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise CheckpointError(
                f"Unsupported checkpoint format version: {payload.get('format_version')!r}"
            )
        _validate_common(payload, "checkpoint")
        for key in ("policy_state_dict", "target_state_dict", "optimizer_state_dict"):
            if not isinstance(payload.get(key), Mapping):
                raise CheckpointError(f"Checkpoint field {key} is invalid")
        epsilon = payload.get("epsilon")
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
            raise CheckpointError("Checkpoint epsilon is invalid")
        for key in ("updates", "run_episode", "trained_episodes"):
            value = payload.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CheckpointError(f"Checkpoint field {key} is invalid")
        return payload

    # ------------------------------------------------------------------ #
    # Inference models (Save Model / Load Model)
    # ------------------------------------------------------------------ #
    def save_model(
        self,
        *,
        policy_network: nn.Module,
        trained_episodes: int,
        action_masking: bool = False,
        state_encoder: str = "legacy",
    ) -> None:
        payload = {
            "format_version": MODEL_FORMAT_VERSION,
            "model_version": MODEL_VERSION,
            "architecture": validate_architecture(policy_network.architecture),
            "state_dict": _cpu_state_dict(policy_network),
            "trained_episodes": int(trained_episodes),
            "saved_at": now_iso(),
        }
        if action_masking:
            payload["action_masking"] = True
        if state_encoder and state_encoder != "legacy":
            payload["state_encoder"] = str(state_encoder)
        _atomic_torch_save(payload, self.model_path)

    def load_model(self) -> Dict[str, Any]:
        """Load and structurally validate the exported inference model payload."""
        payload = _read_torch_file(self.model_path, "model")
        missing = [key for key in _MODEL_KEYS if key not in payload]
        if missing:
            raise CheckpointError(f"Model file is missing fields: {', '.join(missing)}")
        if payload.get("format_version") != MODEL_FORMAT_VERSION:
            raise CheckpointError(
                f"Unsupported model format version: {payload.get('format_version')!r}"
            )
        _validate_common(payload, "model")
        if not isinstance(payload.get("state_dict"), Mapping):
            raise CheckpointError("Model state_dict is invalid")
        return payload

    def save_best_model(
        self,
        *,
        policy_network: nn.Module,
        trained_episodes: int,
        best_score: int,
        best_episode: Optional[int] = None,
        run_id: Optional[int] = None,
        action_masking: bool = False,
        state_encoder: str = "legacy",
    ) -> None:
        """Atomically save the best-scoring model seen during training."""
        score = int(best_score)
        if score < 0:
            raise ValueError("best_score must be non-negative")
        payload: Dict[str, Any] = {
            "format_version": MODEL_FORMAT_VERSION,
            "model_version": MODEL_VERSION,
            "architecture": validate_architecture(policy_network.architecture),
            "state_dict": _cpu_state_dict(policy_network),
            "trained_episodes": int(trained_episodes),
            "best_score": score,
            "saved_at": now_iso(),
        }
        if best_episode is not None:
            payload["best_episode"] = int(best_episode)
        if run_id is not None:
            payload["run_id"] = int(run_id)
        if action_masking:
            payload["action_masking"] = True
        if state_encoder and state_encoder != "legacy":
            payload["state_encoder"] = str(state_encoder)
        _atomic_torch_save(payload, self.best_model_path)

    def load_best_model(self) -> Dict[str, Any]:
        """Load and structurally validate the best-scoring model payload."""
        payload = _read_torch_file(self.best_model_path, "best model")
        missing = [key for key in _MODEL_KEYS if key not in payload]
        if missing:
            raise CheckpointError(
                f"Best model file is missing fields: {', '.join(missing)}"
            )
        if payload.get("format_version") != MODEL_FORMAT_VERSION:
            raise CheckpointError(
                f"Unsupported model format version: {payload.get('format_version')!r}"
            )
        _validate_common(payload, "best model")
        if not isinstance(payload.get("state_dict"), Mapping):
            raise CheckpointError("Best model state_dict is invalid")
        score = payload.get("best_score")
        if isinstance(score, bool) or not isinstance(score, int) or score < 0:
            raise CheckpointError("Best model best_score is invalid")
        return payload

    def best_model_metadata(self) -> Optional[Dict[str, Any]]:
        """Best-effort best-model metadata, or ``None`` when unavailable."""
        if not self.best_model_path.is_file():
            return None
        try:
            payload = _read_torch_file(self.best_model_path, "best model")
            architecture = validate_architecture(payload.get("architecture"))
        except (CheckpointError, ArchitectureError):
            return None
        score = payload.get("best_score")
        if isinstance(score, bool) or not isinstance(score, int) or score < 0:
            return None
        run_id = payload.get("run_id")
        trained = payload.get("trained_episodes")
        return {
            "architecture": architecture,
            "best_score": score,
            "run_id": run_id if isinstance(run_id, int) and not isinstance(run_id, bool) else None,
            "trained_episodes": (
                trained if isinstance(trained, int) and not isinstance(trained, bool) else None
            ),
        }
