"""Shared pytest configuration for the DL Snake test-suite.

Puts the project root on ``sys.path`` (so ``config``, ``game``, ``ai`` ... can be
imported regardless of the working directory pytest is launched from) and forces
SDL's headless dummy drivers so UI tests never open a real window or audio device.
"""

from __future__ import annotations

import os
import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
# Keep Matplotlib headless even if imported outside the statistics module.
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_ui_language():
    """Every test starts and ends in English, regardless of persisted preferences."""
    from ui.i18n import set_language

    set_language("en")
    yield
    set_language("en")


@pytest.fixture()
def tiny_settings():
    """Very small, fast training configuration used by training / UI tests."""
    from config import Settings

    settings = Settings()
    cfg = settings.training
    cfg.episodes = 6
    cfg.neurons = 16
    cfg.hidden_layers = 1
    cfg.learning_starts = 24
    cfg.batch_size = 8
    cfg.replay_capacity = 200
    cfg.checkpoint_interval = 3
    cfg.target_update_freq = 10
    cfg.epsilon_start = 1.0
    cfg.epsilon_min = 0.05
    cfg.epsilon_decay = 0.8
    cfg.max_steps_without_food = 30
    cfg.learning_rate = 0.001
    settings.playback.live_speed = 60.0
    settings.playback.human_speed = 30.0
    return settings
