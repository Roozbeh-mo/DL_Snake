"""Deep Q-Network function approximators (MLP and CNN)."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

MODEL_VERSION = "1.0"

_ARCH_BOUNDS: Dict[str, tuple[int, int]] = {
    "state_dim": (1, 1000),
    "action_dim": (1, 100),
    "hidden_layers": (1, 5),
    "neurons": (8, 1024),
}
ARCHITECTURE_KEYS = tuple(_ARCH_BOUNDS.keys())

_CNN_ARCH_BOUNDS: Dict[str, tuple[int, int]] = {
    "grid_channels": (1, 32),
    "grid_height": (4, 40),
    "grid_width": (4, 40),
    "conv_layers": (1, 4),
    "conv_channels": (4, 128),
}
NETWORK_TYPES = ("mlp", "cnn")


class ArchitectureError(ValueError):
    """Raised when a network architecture description is invalid."""


def validate_architecture(architecture: Any) -> Dict[str, Any]:
    """Validate and normalise an architecture dictionary.

    Architecture metadata travels with every saved model and checkpoint so that
    weights can never be loaded into a network of a different shape.  Legacy
    MLP architectures keep exactly the four original keys; CNN architectures
    add the board-grid shape and convolution settings.
    """
    if not isinstance(architecture, dict):
        raise ArchitectureError("architecture must be a dictionary")
    network_type = architecture.get("network_type", "mlp")
    if not isinstance(network_type, str) or network_type not in NETWORK_TYPES:
        raise ArchitectureError(
            f"architecture.network_type must be one of {NETWORK_TYPES}"
        )
    normalised: Dict[str, Any] = {}
    for key, (low, high) in _ARCH_BOUNDS.items():
        value = architecture.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ArchitectureError(f"architecture.{key} must be an integer")
        if not (low <= value <= high):
            raise ArchitectureError(f"architecture.{key} must be between {low} and {high}")
        normalised[key] = value
    if network_type == "mlp":
        return normalised
    for key, (low, high) in _CNN_ARCH_BOUNDS.items():
        value = architecture.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ArchitectureError(f"architecture.{key} must be an integer")
        if not (low <= value <= high):
            raise ArchitectureError(f"architecture.{key} must be between {low} and {high}")
        normalised[key] = value
    expected = (
        normalised["grid_channels"]
        * normalised["grid_height"]
        * normalised["grid_width"]
    )
    if normalised["state_dim"] != expected:
        raise ArchitectureError(
            "architecture.state_dim must equal grid_channels * grid_height * grid_width"
        )
    normalised["network_type"] = "cnn"
    return normalised


def network_type_of(architecture: Any) -> str:
    """Return ``"cnn"`` for grid architectures and ``"mlp"`` otherwise."""
    if isinstance(architecture, dict) and architecture.get("network_type") == "cnn":
        return "cnn"
    return "mlp"


def make_architecture(encoder: Any, training_config: Any, action_dim: int) -> Dict[str, Any]:
    """Build the architecture dictionary that matches a state *encoder*."""
    architecture: Dict[str, Any] = {
        "state_dim": int(encoder.state_dim),
        "action_dim": int(action_dim),
        "hidden_layers": int(training_config.hidden_layers),
        "neurons": int(training_config.neurons),
    }
    if getattr(encoder, "name", "") == "grid":
        architecture.update(
            {
                "network_type": "cnn",
                "grid_channels": int(encoder.channels),
                "grid_height": int(encoder.height),
                "grid_width": int(encoder.width),
                "conv_layers": 2,
                "conv_channels": 16,
            }
        )
    return validate_architecture(architecture)


class DQNetwork(nn.Module):
    """Multi-layer perceptron mapping observations to action values Q(s, a).

    ``hidden_layers`` fully-connected ReLU layers of width ``neurons`` sit
    between the input vector and a linear output layer with ``action_dim``
    units (one Q-value per action).
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_layers: int = 2, neurons: int = 128):
        super().__init__()
        architecture = validate_architecture(
            {
                "state_dim": int(state_dim),
                "action_dim": int(action_dim),
                "hidden_layers": int(hidden_layers),
                "neurons": int(neurons),
            }
        )
        self.architecture: Dict[str, Any] = architecture

        layers: list[nn.Module] = []
        in_features = architecture["state_dim"]
        for _ in range(architecture["hidden_layers"]):
            linear = nn.Linear(in_features, architecture["neurons"])
            nn.init.kaiming_uniform_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.ReLU())
            in_features = architecture["neurons"]
        output = nn.Linear(in_features, architecture["action_dim"])
        nn.init.kaiming_uniform_(output.weight, nonlinearity="linear")
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.net = nn.Sequential(*layers)

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNQNetwork(nn.Module):
    """Convolutional Q-network over full-board grid observations.

    The flattened grid observation is reshaped to
    ``(batch, grid_channels, grid_height, grid_width)``.  A small stack of
    3x3 convolutions (channels double at each layer) feeds a fully-connected
    head with ``hidden_layers`` layers of width ``neurons`` and one Q-value per
    action.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_layers: int = 2,
        neurons: int = 128,
        grid_channels: int = 8,
        grid_height: int = 10,
        grid_width: int = 10,
        conv_layers: int = 2,
        conv_channels: int = 16,
    ):
        super().__init__()
        architecture = validate_architecture(
            {
                "state_dim": int(state_dim),
                "action_dim": int(action_dim),
                "hidden_layers": int(hidden_layers),
                "neurons": int(neurons),
                "network_type": "cnn",
                "grid_channels": int(grid_channels),
                "grid_height": int(grid_height),
                "grid_width": int(grid_width),
                "conv_layers": int(conv_layers),
                "conv_channels": int(conv_channels),
            }
        )
        self.architecture: Dict[str, Any] = architecture

        convolutions: list[nn.Module] = []
        in_channels = architecture["grid_channels"]
        for layer in range(architecture["conv_layers"]):
            out_channels = architecture["conv_channels"] * (2 ** layer)
            convolution = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            nn.init.kaiming_uniform_(convolution.weight, nonlinearity="relu")
            nn.init.zeros_(convolution.bias)
            convolutions.append(convolution)
            convolutions.append(nn.ReLU())
            in_channels = out_channels
        self.conv = nn.Sequential(*convolutions)

        flattened = (
            in_channels * architecture["grid_height"] * architecture["grid_width"]
        )
        layers: list[nn.Module] = []
        in_features = flattened
        for _ in range(architecture["hidden_layers"]):
            linear = nn.Linear(in_features, architecture["neurons"])
            nn.init.kaiming_uniform_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.ReLU())
            in_features = architecture["neurons"]
        output = nn.Linear(in_features, architecture["action_dim"])
        nn.init.kaiming_uniform_(output.weight, nonlinearity="linear")
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.head = nn.Sequential(*layers)

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        arch = self.architecture
        if x.dim() == 2:
            x = x.reshape(
                x.shape[0],
                arch["grid_channels"],
                arch["grid_height"],
                arch["grid_width"],
            )
        elif x.dim() == 3:
            x = x.reshape(
                1,
                arch["grid_channels"],
                arch["grid_height"],
                arch["grid_width"],
            )
        features = self.conv(x)
        return self.head(features.flatten(1))


def build_network(architecture: Dict[str, Any]) -> nn.Module:
    """Create a :class:`DQNetwork` or :class:`CNNQNetwork` from architecture metadata."""
    arch = validate_architecture(architecture)
    if arch.get("network_type") == "cnn":
        return CNNQNetwork(
            arch["state_dim"],
            arch["action_dim"],
            hidden_layers=arch["hidden_layers"],
            neurons=arch["neurons"],
            grid_channels=arch["grid_channels"],
            grid_height=arch["grid_height"],
            grid_width=arch["grid_width"],
            conv_layers=arch["conv_layers"],
            conv_channels=arch["conv_channels"],
        )
    return DQNetwork(
        arch["state_dim"],
        arch["action_dim"],
        hidden_layers=arch["hidden_layers"],
        neurons=arch["neurons"],
    )
