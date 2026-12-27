"""Application controller: wires engine, DQN agent, storage and UI together."""

from __future__ import annotations

import time

import shutil

import logging
import os
import sys
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pygame

from ai.agent import DQNAgent, device_label, resolve_device
from ai.model import make_architecture, network_type_of
from ai.state_encoder import build_encoder, encoder_for_architecture
from ai.trainer import (
    TrainingSession,
    TrainingSummary,
    TrainingWorker,
    create_fresh_session,
    create_resume_session,
)
from config import GameConfig, PROJECT_ROOT, Settings
from game.environment import SnakeEnvironment
from game.snake import ACTION_COUNT, OPPOSITE, Direction
from storage.checkpoint_manager import CheckpointError, CheckpointManager
from storage.json_manager import load_settings, save_settings
from storage.statistics_store import StatisticsStore
from .components import Button, draw_chip, draw_panel, draw_text, format_int, truncate_text
from .dashboard import DashboardModel, DashboardRenderer
from .game_view import GameView
from .i18n import (
    get_language,
    load_language_preference,
    localize_config_error,
    save_language_preference,
    set_language as set_ui_language,
    shape_text,
    t,
    text_width,
)
from .settings_view import SettingsView
from .statistics import StatisticsView
from .theme import (
    COLORS,
    CONTENT_TOP,
    FPS,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    clear_font_cache,
    get_font,
    mix,
)

logger = logging.getLogger(__name__)

Color = Tuple[int, int, int]

MODEL_STATUS_COLORS = {
    "success": COLORS["green"],
    "info": COLORS["accent"],
    "warning": COLORS["amber"],
    "error": COLORS["danger"],
    "muted": COLORS["text_secondary"],
}

KEY_DIRECTIONS = {
    pygame.K_UP: Direction.UP,
    pygame.K_w: Direction.UP,
    pygame.K_DOWN: Direction.DOWN,
    pygame.K_s: Direction.DOWN,
    pygame.K_LEFT: Direction.LEFT,
    pygame.K_a: Direction.LEFT,
    pygame.K_RIGHT: Direction.RIGHT,
    pygame.K_d: Direction.RIGHT,
}


class AppMode(str, Enum):
    LIVE = "live"
    HUMAN = "human"
    TRAINING = "training"


def _enable_high_dpi() -> None:
    """Make the process DPI-aware so Windows does not bitmap-stretch the window.

    Without this, SDL reports a scaled (logical) desktop, the 1360 x 840 window
    is shrunk to fit it and Windows stretches the rendered pixels — which
    blurs all text.  Must run before ``pygame.init()``.
    """
    if sys.platform != "win32" or os.environ.get("SDL_VIDEODRIVER", "").lower() == "dummy":
        return
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor DPI aware
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:  # pragma: no cover - platform without DPI APIs
        logger.exception("Could not enable DPI awareness — the window may look scaled")


class App:
    """Owns all runtime state and coordinates one window of DL Snake."""

    LIVE_RESTART_DELAY = 1.6  # seconds the game-over overlay stays in Live AI mode

    def __init__(
        self,
        base_dir: Optional[str | Path] = None,
        *,
        seed: Optional[int] = None,
        fullscreen: bool = False,
    ):
        self.base_dir = Path(base_dir) if base_dir is not None else PROJECT_ROOT
        self.data_dir = self.base_dir / "data"
        self.models_dir = self.base_dir / "models"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.data_dir / "settings.json"
        self.preferences_path = self.data_dir / "ui_preferences.json"
        self._seed = seed
        self._seed_counter = 0

        # ---- language (persisted between launches) -------------------- #
        set_ui_language(load_language_preference(self.preferences_path))

        # ---- pygame bootstrap ---------------------------------------- #
        _enable_high_dpi()
        clear_font_cache()
        pygame.init()
        pygame.display.set_caption(t("DL Snake · Deep Q-Network Lab"))
        self.fullscreen = bool(fullscreen)
        self.window = self._create_window()
        # All UI is laid out on a fixed 1360 x 840 canvas and presented scaled to
        # the real window (windowed by default, or fullscreen with --fullscreen / F11)
        # with preserved aspect ratio.
        self.screen = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT)).convert()
        self.clock = pygame.time.Clock()
        self.running = True
        self.time_s = 0.0
        self._background = self._make_background()

        # ---- storage -------------------------------------------------- #
        self.settings, self.settings_warnings = load_settings(self.settings_path)
        self.store = StatisticsStore(self.data_dir)
        self.checkpoints = CheckpointManager(self.models_dir)

        # ---- rendering ------------------------------------------------ #
        self.game_view = GameView()
        self.dashboard = DashboardRenderer()
        self.stats_view = StatisticsView()
        self.settings_view = SettingsView()
        self.modal: Optional[str] = None  # "statistics" | "settings" | None
        self._stats_records: List[Dict[str, Any]] = []
        self.buttons: Dict[str, Button] = {}
        self.top_buttons: Dict[str, Button] = {}
        self._build_buttons()
        self._build_top_buttons()

        # ---- runtime state -------------------------------------------- #
        self.device = resolve_device()
        self.device_text = "CUDA" if self.device.type == "cuda" else "CPU"
        self.device_detail = device_label(self.device)
        self.mode: AppMode = AppMode.HUMAN
        self.env: SnakeEnvironment = self._new_env()
        self.agent: Optional[DQNAgent] = None  # trained / loaded policy
        self.untrained_agent: Optional[DQNAgent] = None  # random fallback policy
        self.agent_trained_episodes: int = 0
        self._model_value_key: str = "Untrained"
        self._model_value_kwargs: Dict[str, Any] = {}
        self._model_sub_key: str = "no model loaded"
        self._model_sub_kwargs: Dict[str, Any] = {}
        self.model_status_kind = "warning"
        self.training_active = False
        self.worker: Optional[TrainingWorker] = None
        self.last_training_snapshot: Optional[Dict[str, Any]] = None
        self._last_training_status: Optional[Tuple[str, Dict[str, Any], str, Dict[str, Any], Color]] = None

        self.paused = False
        self.human_started = False
        self.accumulator = 0.0
        self.game_over_at: Optional[float] = None
        self.game_over_reason: Optional[str] = None
        self.current_q_values: Optional[List[float]] = None
        self.chosen_action: Optional[int] = None

        self._message_segments: List[Tuple[str, Dict[str, Any]]] = [("Ready.", {})]
        self.message = t("Ready.")
        self.message_kind = "muted"

        self._autoload()

    # ------------------------------------------------------------------ #
    # Display, scaling and mouse coordinate mapping
    # ------------------------------------------------------------------ #
    def _create_window(self) -> pygame.Surface:
        """Create the real OS window.

        Windowed (the default) is resizable so the user can shrink, maximize
        or minimize it like any desktop app; fullscreen is opt-in (``F11`` or
        ``--fullscreen``) and uses the desktop resolution.
        """
        if self.fullscreen:
            try:
                return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            except pygame.error:
                logger.exception("Fullscreen mode is unavailable — falling back to a window")
                self.fullscreen = False
        # Windowed mode: 1360 x 840 when the desktop has room, otherwise shrink
        # the window (the canvas is letterboxed to whatever size the window gets).
        width, height = WINDOW_WIDTH, WINDOW_HEIGHT
        try:
            desktop_sizes = pygame.display.get_desktop_sizes()
        except pygame.error:  # pragma: no cover - very old SDL
            desktop_sizes = []
        if desktop_sizes:
            desktop_w, desktop_h = desktop_sizes[0]
            scale = min(1.0, (desktop_w - 80) / WINDOW_WIDTH, (desktop_h - 100) / WINDOW_HEIGHT)
            if scale < 1.0:
                width = max(640, int(WINDOW_WIDTH * scale))
                height = max(400, int(WINDOW_HEIGHT * scale))
        return pygame.display.set_mode((width, height), pygame.RESIZABLE)

    def _viewport_rect(self) -> pygame.Rect:
        """Area of the real window that shows the 1360 x 840 canvas (letterboxed)."""
        win_w, win_h = self.window.get_size()
        if win_w <= 0 or win_h <= 0:
            return pygame.Rect(0, 0, 0, 0)
        scale = min(win_w / WINDOW_WIDTH, win_h / WINDOW_HEIGHT)
        width = max(1, int(round(WINDOW_WIDTH * scale)))
        height = max(1, int(round(WINDOW_HEIGHT * scale)))
        return pygame.Rect((win_w - width) // 2, (win_h - height) // 2, width, height)

    def _window_to_canvas(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        """Convert real-window pixel coordinates to logical canvas coordinates."""
        viewport = self._viewport_rect()
        if viewport.width <= 0 or viewport.height <= 0:
            return (-1, -1)
        x = (pos[0] - viewport.x) * WINDOW_WIDTH / viewport.width
        y = (pos[1] - viewport.y) * WINDOW_HEIGHT / viewport.height
        return (int(round(x)), int(round(y)))

    def _canvas_to_window(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        """Convert logical canvas coordinates to real-window pixel coordinates."""
        viewport = self._viewport_rect()
        x = viewport.x + pos[0] * viewport.width / WINDOW_WIDTH
        y = viewport.y + pos[1] * viewport.height / WINDOW_HEIGHT
        return (int(round(x)), int(round(y)))

    def _logical_mouse_pos(self) -> Tuple[int, int]:
        return self._window_to_canvas(pygame.mouse.get_pos())

    def _translate_window_event(self, event: pygame.event.Event) -> pygame.event.Event:
        """Map mouse positions of an OS event from window space to canvas space.

        Tests and programmatic callers feed logical coordinates straight into
        :meth:`handle_event`; only the real event pump (``run``) translates.
        """
        if event.type in (pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
            data = dict(event.dict)
            if "pos" in data:
                data["pos"] = self._window_to_canvas(data["pos"])
            return pygame.event.Event(event.type, data)
        return event

    def set_fullscreen(self, enabled: bool) -> None:
        """Switch between real fullscreen and a resizable window (F11)."""
        enabled = bool(enabled)
        if enabled == self.fullscreen and self.window is not None:
            return
        self.fullscreen = enabled
        self.window = self._create_window()
        self._update_top_button_labels()

    def toggle_fullscreen(self) -> None:
        """Toggle fullscreen on/off (bound to F11)."""
        self.set_fullscreen(not self.fullscreen)

    def minimize_window(self) -> None:
        """Iconify the application window (top-bar — button or native title bar)."""
        try:
            pygame.display.iconify()
        except pygame.error:  # pragma: no cover - platform without iconify
            logger.exception("Could not minimize the window")

    @property
    def language(self) -> str:
        return get_language()

    def set_language(self, language: str) -> str:
        """Switch the whole UI language, persist it and refresh open dialogs."""
        code = set_ui_language(language)
        try:
            save_language_preference(self.preferences_path, code)
        except Exception:  # disk full / permissions — UI still switches
            logger.exception("Could not persist language preference")
        self._update_message()
        self.settings_view.refresh_language()
        self.stats_view.refresh_language()
        self._update_top_button_labels()
        pygame.display.set_caption(t("DL Snake · Deep Q-Network Lab"))
        return code

    def toggle_language(self) -> str:
        """Toggle English ↔ فارسی (top-bar / modal language button, F2)."""
        return self.set_language("fa" if get_language() == "en" else "en")

    def present(self) -> None:
        """Present the logical canvas on the real window, scaled and letterboxed."""
        viewport = self._viewport_rect()
        if viewport.width <= 0 or viewport.height <= 0:
            return
        if viewport.size != (WINDOW_WIDTH, WINDOW_HEIGHT):
            self.window.fill(COLORS["bg"])
            scaled = pygame.transform.smoothscale(self.screen, viewport.size)
            self.window.blit(scaled, viewport.topleft)
        elif viewport.topleft != (0, 0):
            self.window.fill(COLORS["bg"])
            self.window.blit(self.screen, viewport.topleft)
        else:
            self.window.blit(self.screen, (0, 0))
        pygame.display.flip()

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    def _make_background(self) -> pygame.Surface:
        surface = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        top = (13, 20, 33)
        bottom = COLORS["bg"]
        for y in range(WINDOW_HEIGHT):
            t = min(1.0, y / 560.0)
            pygame.draw.line(surface, mix(top, bottom, t), (0, y), (WINDOW_WIDTH, y))
        return surface

    def _build_buttons(self) -> None:
        panel_x, panel_y, panel_w = 20, 668, 600
        pad, gap, bw, bh = 14, 8, 137, 36
        x0 = panel_x + pad
        rows = (panel_y + 14, panel_y + 14 + bh + gap, panel_y + 14 + 2 * (bh + gap))
        layout = [
            [
                ("start_training", "Start Training", "primary"),
                ("stop_training", "Stop Training", "danger"),
                ("resume_training", "Resume Training", "secondary"),
                ("live_ai", "Live AI", "success"),
            ],
            [
                ("human_play", "Human Play", "secondary"),
                ("reset_game", "Reset Game", "secondary"),
                ("pause_game", "Pause", "secondary"),
                ("load_best_model", "Load Best", "secondary"),
            ],
            [
                ("save_model", "Save Model", "secondary"),
                ("load_model", "Load Model", "secondary"),
                ("view_statistics", "View Statistics", "secondary"),
                ("settings", "Settings", "secondary"),
            ],
        ]
        for row_index, row in enumerate(layout):
            for col_index, (action, label, variant) in enumerate(row):
                rect = (x0 + col_index * (bw + gap), rows[row_index], bw, bh)
                self.buttons[action] = Button(rect, label, action, variant=variant, font_size=11)
        # keyboard shortcut hints sit just below the control panel
        self._hint_rect = pygame.Rect(x0, panel_y + 152 + 1, panel_w - 2 * pad, 16)

    def _build_top_buttons(self) -> None:
        """Top-bar window controls and the language switch."""
        y, height, gap = 17, 30, 8
        lang_w, win_w, min_w = 92, 96, 38
        lang_x = WINDOW_WIDTH - 20 - lang_w
        win_x = lang_x - gap - win_w
        min_x = win_x - gap - min_w
        self.top_buttons = {
            "minimize": Button((min_x, y, min_w, height), "—", "minimize", font_size=13),
            "window_mode": Button((win_x, y, win_w, height), "Fullscreen", "window_mode", font_size=10),
            "language": Button((lang_x, y, lang_w, height), "فارسی", "language", font_size=11),
        }
        self._update_top_button_labels()

    def _update_top_button_labels(self) -> None:
        if not self.top_buttons:
            return
        self.top_buttons["language"].label = "English" if get_language() == "fa" else "فارسی"
        self.top_buttons["window_mode"].label = t("Windowed") if self.fullscreen else t("Fullscreen")
        self.top_buttons["minimize"].label = "—"

    # ------------------------------------------------------------------ #
    # Localized status descriptors (resolve lazily so toggling language
    # immediately refreshes every visible status and message)
    # ------------------------------------------------------------------ #
    @property
    def model_status_value(self) -> str:
        return t(self._model_value_key, **self._model_value_kwargs)

    @model_status_value.setter
    def model_status_value(self, value: str) -> None:
        self._model_value_key = str(value)
        self._model_value_kwargs = {}

    @property
    def model_status_sub(self) -> str:
        return t(self._model_sub_key, **self._model_sub_kwargs)

    @model_status_sub.setter
    def model_status_sub(self, value: str) -> None:
        self._model_sub_key = str(value)
        self._model_sub_kwargs = {}

    @property
    def last_training_status(self) -> Optional[Tuple[str, str, Color]]:
        if self._last_training_status is None:
            return None
        title_key, title_kwargs, sub_key, sub_kwargs, color = self._last_training_status
        return (t(title_key, **title_kwargs), t(sub_key, **sub_kwargs), color)

    @last_training_status.setter
    def last_training_status(self, value: Optional[Tuple[str, str, Color]]) -> None:
        if value is None:
            self._last_training_status = None
        else:
            title, sub, color = value
            self._set_last_training_status(str(title), str(sub), color)

    def _set_model_status(
        self,
        value_key: str,
        sub_key: str,
        kind: str,
        *,
        value_kwargs: Optional[Dict[str, Any]] = None,
        sub_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._model_value_key = value_key
        self._model_value_kwargs = dict(value_kwargs or {})
        self._model_sub_key = sub_key
        self._model_sub_kwargs = dict(sub_kwargs or {})
        self.model_status_kind = kind

    def _set_last_training_status(
        self,
        title_key: str,
        sub_key: str,
        color: Color,
        *,
        title_kwargs: Optional[Dict[str, Any]] = None,
        sub_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._last_training_status = (
            str(title_key),
            dict(title_kwargs or {}),
            str(sub_key),
            dict(sub_kwargs or {}),
            color,
        )

    # ------------------------------------------------------------------ #
    # Environments, seeding and status helpers
    # ------------------------------------------------------------------ #
    def _runtime_encoder(self):
        """State encoder for the environment: follow the loaded agent if any."""
        game_config = GameConfig()
        agent = getattr(self, "agent", None)
        if agent is not None:
            try:
                return encoder_for_architecture(
                    agent.architecture, game_config.width, game_config.height
                )
            except ValueError:
                logger.exception("Loaded architecture has no matching state encoder")
        return build_encoder(
            self.settings.training.state_encoder,
            game_config.width,
            game_config.height,
        )

    def _new_env(self) -> SnakeEnvironment:
        seed = None
        if self._seed is not None:
            seed = self._seed + self._seed_counter
            self._seed_counter += 1
        return SnakeEnvironment.from_settings(
            self.settings, seed=seed, encoder=self._runtime_encoder()
        )

    def _interval(self) -> float:
        speed = (
            self.settings.playback.live_speed
            if self.mode == AppMode.LIVE
            else self.settings.playback.human_speed
        )
        return 1.0 / max(1.0, float(speed))

    def set_message(self, text: str, kind: str = "info", **kwargs: Any) -> None:
        self._message_segments = [(str(text), dict(kwargs))]
        self.message_kind = kind if kind in ("info", "success", "warning", "error", "muted") else "info"
        self._update_message()

    def set_message_segments(self, segments: List[Tuple[str, Dict[str, Any]]], kind: str = "info") -> None:
        """Set a message composed of several translatable segments."""
        self._message_segments = [(str(template), dict(kwargs)) for template, kwargs in segments]
        self.message_kind = kind if kind in ("info", "success", "warning", "error", "muted") else "info"
        self._update_message()

    def _update_message(self) -> None:
        self.message = "".join(t(template, **kwargs) for template, kwargs in self._message_segments)

    @staticmethod
    def _warning_segments(warning: str) -> List[Tuple[str, Dict[str, Any]]]:
        raw = str(warning)
        prefix = "settings.json rejected ("
        suffix = "); defaults restored"
        if raw.startswith(prefix) and raw.endswith(suffix):
            detail = raw[len(prefix) : -len(suffix)]
            return [("settings.json rejected ({error}); defaults restored", {"error": localize_config_error(detail)})]
        return [(raw, {})]

    def _settings_architecture(self) -> Dict[str, Any]:
        cfg = self.settings.training
        if hasattr(self, "env"):
            return make_architecture(self.env.encoder, cfg, ACTION_COUNT)
        return {
            "state_dim": 18,
            "action_dim": ACTION_COUNT,
            "hidden_layers": int(cfg.hidden_layers),
            "neurons": int(cfg.neurons),
        }

    @staticmethod
    def _format_architecture(architecture: Dict[str, Any]) -> str:
        if network_type_of(architecture) == "cnn":
            widths = [
                f"{architecture['grid_channels']}×{architecture['grid_height']}×{architecture['grid_width']} CNN"
            ]
        else:
            widths = [str(architecture["state_dim"])]
        widths += [str(architecture["neurons"])] * int(architecture["hidden_layers"])
        widths.append(str(architecture["action_dim"]))
        return " → ".join(widths)

    def _set_loaded_agent(self, agent: DQNAgent, trained_episodes: int, source: str) -> None:
        agent.action_masking = True  # on by default, older models included
        agent.action_masking = True  # on by default, older models included
        self.agent = agent
        self.untrained_agent = None
        self.agent_trained_episodes = int(trained_episodes)
        if source == "model":
            name = "dqn_model.pt"
        elif source == "best":
            name = "best_dqn_model.pt"
        else:
            name = "checkpoint"
        self._set_model_status(
            "Loaded",
            "{name} · {episodes} ep",
            "info",
            sub_kwargs={"name": name, "episodes": format_int(trained_episodes)},
        )

    # ------------------------------------------------------------------ #
    # Startup / persistence of the agent
    # ------------------------------------------------------------------ #
    def _read_saved_agent(self) -> Tuple[DQNAgent, int, str]:
        """Load the exported model, falling back to the checkpoint if needed."""
        errors: List[str] = []
        if self.checkpoints.has_model():
            try:
                payload = self.checkpoints.load_model()
                agent = DQNAgent.from_model_payload(payload, self.settings.training, device=self.device)
                trained = payload.get("trained_episodes", 0)
                return agent, int(trained) if isinstance(trained, int) else 0, "model"
            except CheckpointError as exc:
                errors.append(str(exc))
        if self.checkpoints.has_checkpoint():
            try:
                payload = self.checkpoints.load_checkpoint()
                agent = DQNAgent.from_checkpoint(payload, self.settings.training, device=self.device)
                agent.epsilon = float(self.settings.training.epsilon_min)
                agent.update_target_network()
                trained = payload.get("trained_episodes", 0)
                return agent, int(trained) if isinstance(trained, int) else 0, "checkpoint"
            except CheckpointError as exc:
                errors.append(str(exc))
        raise CheckpointError(errors[-1] if errors else "no saved model found at models/dqn_model.pt")

    def _autoload(self) -> None:
        warning = self.settings_warnings[0] if self.settings_warnings else None
        try:
            agent, trained, source = self._read_saved_agent()
        except CheckpointError as exc:
            self._enter_human(announce=False)
            if self.checkpoints.has_model() or self.checkpoints.has_checkpoint():
                self.set_message("Saved model could not be loaded: {error}", "error", error=exc)
            elif warning:
                self.set_message_segments(self._warning_segments(warning), "warning")
            else:
                self.set_message(
                    "No trained model yet — press Start Training to teach the DQN agent, or play with arrow keys.",
                    "info",
                )
            return
        self._set_loaded_agent(agent, trained, source)
        self._enter_live(announce=False)
        loaded_template = f"Loaded {source} · trained with {{episodes}} episodes"
        episodes = format_int(trained)
        if warning:
            self.set_message_segments(
                [*self._warning_segments(warning), (" · ", {}), (loaded_template, {"episodes": episodes})],
                "warning",
            )
        else:
            self.set_message(
                loaded_template + ". Live AI is using the greedy policy.",
                "success",
                episodes=episodes,
            )

    def save_model(self) -> None:
        if self.agent is None:
            self.set_message("Nothing to save yet — train or load a model first.", "warning")
            return
        try:
            self.checkpoints.save_model(
                policy_network=self.agent.policy_network,
                trained_episodes=self.agent_trained_episodes,
                action_masking=self.agent.action_masking,
                state_encoder="grid"
                if network_type_of(self.agent.architecture) == "cnn"
                else "legacy",
            )
        except Exception as exc:  # disk full, permissions, ...
            logger.exception("Saving model failed")
            self.set_message("Could not save model: {error}", "error", error=exc)
            return
        self._set_model_status(
            "Saved",
            "dqn_model.pt · {episodes} ep",
            "success",
            sub_kwargs={"episodes": format_int(self.agent_trained_episodes)},
        )
        self.set_message(
            "Model saved to models/dqn_model.pt ({episodes} episodes of training).",
            "success",
            episodes=format_int(self.agent_trained_episodes),
        )

    def load_model(self) -> None:
        if self.training_active:
            return
        try:
            agent, trained, source = self._read_saved_agent()
        except CheckpointError as exc:
            self.set_message("Load failed: {error}", "error", error=exc)
            return
        self._set_loaded_agent(agent, trained, source)
        if self.mode == AppMode.LIVE:
            self._start_live_episode()
        if source == "model":
            template = "Model loaded from models/dqn_model.pt · {episodes} episodes trained."
        else:
            template = "Model loaded from the training checkpoint · {episodes} episodes trained."
        self.set_message(template, "success", episodes=format_int(trained))

    def load_best_model(self) -> None:
        if self.training_active:
            return
        if not self.checkpoints.has_best_model():
            self.set_message(
                "No best model found yet — train first or check models/best_dqn_model.pt.",
                "warning",
            )
            return
        try:
            payload = self.checkpoints.load_best_model()
            agent = DQNAgent.from_model_payload(payload, self.settings.training, device=self.device)
        except CheckpointError as exc:
            self.set_message("Load failed: {error}", "error", error=exc)
            return
        trained = payload.get("trained_episodes", 0)
        score = payload.get("best_score", 0)
        self._set_loaded_agent(
            agent, int(trained) if isinstance(trained, int) else 0, "best"
        )
        if self.mode == AppMode.LIVE:
            self._start_live_episode()
        self.set_message(
            "Best model loaded from models/best_dqn_model.pt · best score {score} · {episodes} episodes trained.",
            "success",
            score=score if isinstance(score, int) else 0,
            episodes=format_int(int(trained) if isinstance(trained, int) else 0),
        )

    # ------------------------------------------------------------------ #
    # Mode switching
    # ------------------------------------------------------------------ #
    def _reset_episode_flags(self) -> None:
        self.paused = False
        self.human_started = False
        self.accumulator = 0.0
        self.game_over_at = None
        self.game_over_reason = None
        self.current_q_values = None
        self.chosen_action = None

    def _start_live_episode(self) -> None:
        self.env = self._new_env()
        self.accumulator = self._interval()
        self.game_over_at = None
        self.game_over_reason = None
        self.current_q_values = None
        self.chosen_action = None

    def _ensure_live_policy(self) -> Optional[DQNAgent]:
        if self.agent is not None:
            return self.agent
        architecture = self._settings_architecture()
        if self.untrained_agent is None or self.untrained_agent.architecture != architecture:
            self.untrained_agent = DQNAgent(
                self.env.state_dim,
                ACTION_COUNT,
                self.settings.training,
                device=self.device,
                architecture=architecture,
            )
            self._set_model_status("Untrained", "random policy", "warning")
        return self.untrained_agent

    def _enter_live(self, announce: bool = True) -> None:
        self.mode = AppMode.LIVE
        self._reset_episode_flags()
        self.env = self._new_env()
        policy = self._ensure_live_policy()
        self.accumulator = self._interval()
        if announce:
            if self.agent is not None:
                template = (
                    "Live AI — greedy policy from loaded model at {speed} steps/s."
                    if self.agent_trained_episodes
                    else "Live AI — greedy policy from trained network at {speed} steps/s."
                )
                self.set_message(template, "info", speed=f"{self.settings.playback.live_speed:g}")
            else:
                self.set_message(
                    "Live AI — no trained model yet: the network is untrained (random policy). Press Start Training.",
                    "warning",
                )

    def _enter_human(self, announce: bool = True) -> None:
        self.mode = AppMode.HUMAN
        self._reset_episode_flags()
        self.env = self._new_env()
        if announce:
            self.set_message(
                "Human Play — use arrow keys / WASD to move. Speed {speed} steps/s.",
                "info",
                speed=f"{self.settings.playback.human_speed:g}",
            )

    def reset_game(self) -> None:
        if self.training_active:
            return
        if self.mode == AppMode.LIVE:
            self.paused = False
            self._start_live_episode()
            self.accumulator = self._interval()
            self.set_message("New live episode started.", "muted")
        else:
            self._enter_human(announce=False)
            self.set_message("New human episode — press an arrow key or WASD to start.", "muted")

    def _toggle_pause(self) -> None:
        if self.training_active or self.modal is not None or self.mode not in (AppMode.LIVE, AppMode.HUMAN):
            return
        self.paused = not self.paused
        if not self.paused and self.mode == AppMode.LIVE:
            self.accumulator = min(self.accumulator, self._interval())

    def _currently_running_policy(self) -> Optional[DQNAgent]:
        return self.agent if self.agent is not None else self.untrained_agent

    # ------------------------------------------------------------------ #
    # Training lifecycle
    # ------------------------------------------------------------------ #
    def start_training(self, resume: bool = False) -> None:
        if self.training_active:
            return
        if resume and not self.checkpoints.has_checkpoint():
            self.set_message("No training checkpoint found — start a fresh run first.", "warning")
            return
        try:
            if resume:
                session = create_resume_session(
                    settings=self.settings,
                    store=self.store,
                    checkpoints=self.checkpoints,
                    device=self.device,
                )
            else:
                session = create_fresh_session(
                    settings=self.settings,
                    store=self.store,
                    checkpoints=self.checkpoints,
                    device=self.device,
                )
        except CheckpointError as exc:
            self.set_message("Could not resume training: {error}", "error", error=exc)
            return
        except Exception as exc:
            logger.exception("Could not create training session")
            self.set_message("Could not start training: {error}", "error", error=exc)
            return

        self.modal = None
        self.worker = TrainingWorker(session)
        self.training_active = True
        self.last_training_snapshot = self.worker.snapshot()
        self.mode = AppMode.TRAINING
        self.current_q_values = None
        self.chosen_action = None
        self.game_over_at = None
        self.game_over_reason = None
        try:
            self.worker.start()
        except Exception as exc:  # pragma: no cover - thread start failure is rare
            logger.exception("Could not start training thread")
            self.training_active = False
            self.worker = None
            self.set_message("Could not start training thread: {error}", "error", error=exc)
            return
        episodes = session.settings.training.episodes
        if resume:
            self.set_message(
                "Resumed training from checkpoint ({resumed} episodes in previous session) · {episodes} episodes this session.",
                "info",
                resumed=session.resumed_from_episode,
                episodes=format_int(episodes),
            )
        else:
            self.set_message(
                "Started a fresh training run · {episodes} episodes on {device}.",
                "info",
                episodes=format_int(episodes),
                device=self.device_detail,
            )

    def stop_training(self) -> None:
        if not self.training_active or self.worker is None:
            return
        self.worker.request_stop()
        self.set_message("Stopping training after the current episode — progress will be checkpointed.", "warning")

    def _finalize_training(self, snapshot: Dict[str, Any]) -> None:
        worker = self.worker
        if worker is None:
            return
        summary: Optional[TrainingSummary] = worker.summary
        error = worker.error
        self.training_active = False
        self.worker = None
        self.last_training_snapshot = snapshot

        if error or summary is None:
            self._set_last_training_status("Failed", "see status line", COLORS["danger"])
            if error:
                self.set_message("Training failed: {error}", "error", error=error)
            else:
                self.set_message("Training failed: Training ended unexpectedly.", "error")
            if self.agent is not None:
                self._enter_live(announce=False)
            else:
                self._enter_human(announce=False)
            return

        if summary.episodes_completed <= 0:
            self._set_last_training_status(
                "Stopped" if summary.stopped else "No episodes",
                "stopped before the first episode finished",
                COLORS["amber"] if summary.stopped else COLORS["danger"],
            )
            self.set_message("Training stopped before completing an episode — nothing was overwritten.", "warning")
            if self.agent is not None:
                self._enter_live(announce=False)
            else:
                self._enter_human(announce=False)
            return

        # The session's agent is now the trained policy used by Live AI.
        self.agent = worker.session.agent
        self.untrained_agent = None
        total_trained = self.store.snapshot().total_episodes
        self.agent_trained_episodes = total_trained
        if summary.model_exported:
            self._set_model_status(
                "Trained",
                "dqn_model.pt · {episodes} ep",
                "success",
                sub_kwargs={"episodes": format_int(total_trained)},
            )
        else:
            self._set_model_status("Trained", "checkpoint only (model export failed)", "warning")

        self._set_last_training_status(
            "Stopped" if summary.stopped else "Completed",
            "{completed}/{target} ep this session",
            COLORS["amber"] if summary.stopped else COLORS["green"],
            sub_kwargs={
                "completed": format_int(summary.episodes_completed),
                "target": format_int(summary.episodes_target),
            },
        )
        template = (
            "Training stopped: {completed}/{target} episodes · run mean {mean} · best {best} · ε {epsilon}"
            if summary.stopped
            else "Training completed: {completed}/{target} episodes · run mean {mean} · best {best} · ε {epsilon}"
        )
        message_kwargs = {
            "completed": format_int(summary.episodes_completed),
            "target": format_int(summary.episodes_target),
            "mean": f"{summary.mean_score:.2f}",
            "best": summary.best_score,
            "epsilon": f"{summary.final_epsilon:.3f}",
        }
        if summary.persistence_error:
            self.set_message_segments(
                [
                    (template, message_kwargs),
                    (" · storage warning: {error}", {"error": summary.persistence_error}),
                ],
                "warning",
            )
        else:
            self.set_message_segments(
                [(template, message_kwargs), (".", {})],
                "success" if not summary.stopped else "info",
            )

        self._enter_live(announce=False)

    # ------------------------------------------------------------------ #
    # Modal dialogs
    # ------------------------------------------------------------------ #
    def open_statistics(self) -> None:
        if self.training_active:
            return
        self._stats_records = self.store.history_snapshot()
        self.stats_view.open()
        self.modal = "statistics"

    def open_settings(self) -> None:
        if self.training_active:
            return
        self.settings_view.open(self.settings)
        self.modal = "settings"

    def _close_modal(self) -> None:
        self.modal = None
        self.stats_view.close()
        self.settings_view.close()
        self._stats_records = []

    def _try_apply_settings(self) -> None:
        new_settings = self.settings_view.validated()
        if new_settings is None:
            return
        previous_encoder = self.settings.training.state_encoder
        save_error: Optional[str] = None
        try:
            save_settings(self.settings_path, new_settings)
        except Exception as exc:  # disk full / permissions
            logger.exception("Could not persist settings")
            save_error = str(exc)
        self.settings = new_settings
        if self.agent is None:
            self.untrained_agent = None  # rebuild fallback with the new architecture
            if (
                self.settings.training.state_encoder != previous_encoder
                and self.mode in (AppMode.LIVE, AppMode.HUMAN)
            ):
                # A different encoder changes the observation size: start a
                # fresh episode with the new environment shape.
                self.env = self._new_env()
                self._reset_episode_flags()
        self._close_modal()
        if self.mode in (AppMode.LIVE, AppMode.HUMAN):
            self.accumulator = min(self.accumulator, self._interval())
        if save_error:
            self.set_message("Settings applied in memory, but saving failed: {error}", "warning", error=save_error)
        else:
            self.set_message("Settings applied and saved to data/settings.json.", "success")

    # ------------------------------------------------------------------ #
    # Simulation
    # ------------------------------------------------------------------ #
    def _human_direction(self, direction: Direction) -> None:
        if self.mode != AppMode.HUMAN or self.training_active or self.modal is not None:
            return
        game = self.env.game
        if game.game_over:
            return
        reference = game._turn_queue[-1] if game._turn_queue else game.snake.direction  # noqa: SLF001
        if game.queue_turn(direction):
            if not self.human_started:
                self.human_started = True
                self.accumulator = self._interval()
        elif direction == OPPOSITE[reference]:
            self.set_message(
                "180° reversal is blocked — the snake cannot turn directly into itself. Pick another direction.",
                "warning",
            )

    def _record_casual_score(self, score: int) -> None:
        previous_best = self.store.snapshot().best_score
        try:
            self.store.record_casual_episode(int(score))
        except Exception as exc:
            logger.exception("Could not persist casual episode")
            self.set_message("Episode finished, but statistics could not be saved: {error}", "error", error=exc)
            return
        if score > previous_best:
            self.set_message("New best score: {score} — saved to data/statistics.json.", "success", score=score)

    def _advance_one_step(self) -> None:
        if self.mode == AppMode.LIVE:
            policy = self._ensure_live_policy()
            if policy is None:  # pragma: no cover - defensive
                return
            observation = self.env.observation()
            action = policy.select_action(observation, greedy=True)
            self.current_q_values = [float(value) for value in policy.last_q_values]
            self.chosen_action = int(action)
            output = self.env.step(action)
        else:
            output = self.env.step(None)
            self.current_q_values = None
            self.chosen_action = None
        if output.terminated or output.truncated:
            self.accumulator = 0.0
            self.game_over_at = self.time_s
            if output.info.get("won"):
                self.game_over_reason = "win"
            elif output.truncated:
                self.game_over_reason = "timeout"
            else:
                self.game_over_reason = "collision"
            self._record_casual_score(int(output.info.get("score", 0)))

    def _update_gameplay(self, dt: float) -> None:
        if self.mode not in (AppMode.LIVE, AppMode.HUMAN) or self.training_active:
            return
        if self.paused:
            return
        if self.game_over_at is not None:
            if self.mode == AppMode.LIVE and self.time_s - self.game_over_at >= self.LIVE_RESTART_DELAY:
                self._start_live_episode()
            return
        if self.mode == AppMode.HUMAN and not self.human_started:
            return
        if self.env.done:
            return
        interval = self._interval()
        self.accumulator += dt
        steps = 0
        while self.accumulator >= interval and steps < 16 and not self.env.done:
            self.accumulator -= interval
            self._advance_one_step()
            steps += 1
        if self.accumulator > interval:
            self.accumulator = interval

    # ------------------------------------------------------------------ #
    # Frame update
    # ------------------------------------------------------------------ #
    def update(self, dt: float) -> None:
        self.time_s += dt
        if self.worker is not None:
            snapshot = self.worker.snapshot()
            if self.worker.is_running():
                self.last_training_snapshot = snapshot
                return
            if self.training_active:
                self._finalize_training(snapshot)
            return
        if self.modal is not None:
            return
        self._update_gameplay(dt)

    # ------------------------------------------------------------------ #
    # Input
    # ------------------------------------------------------------------ #
    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return

        if event.type == pygame.VIDEORESIZE:
            if not self.fullscreen:
                width = int(getattr(event, "w", WINDOW_WIDTH))
                height = int(getattr(event, "h", WINDOW_HEIGHT))
                width = max(640, width)
                height = max(400, height)
                try:
                    self.window = pygame.display.set_mode((width, height), pygame.RESIZABLE)
                except pygame.error:  # pragma: no cover - exotic window drivers
                    logger.exception("Could not resize the window")
            return

        if event.type == pygame.KEYDOWN:
            self._handle_keydown(event)
            return

        if event.type == pygame.MOUSEWHEEL:
            if self.modal == "settings":
                self.settings_view.handle_scroll(self._logical_mouse_pos(), event.y)
            return

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._handle_click(event.pos)

    def _handle_keydown(self, event: pygame.event.Event) -> None:
        key = event.key
        if key == pygame.K_F11:
            self.toggle_fullscreen()
            return
        if key == pygame.K_F2:
            self.toggle_language()
            return
        if self.modal == "settings":
            view = self.settings_view
            if view.editing is not None:
                if key == pygame.K_ESCAPE:
                    view.cancel_edit()
                elif key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                    view.commit_edit()
                else:
                    view.handle_text_key(event)
            elif key == pygame.K_ESCAPE:
                self._close_modal()
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._try_apply_settings()
            return

        if self.modal == "statistics":
            if key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER):
                self._close_modal()
            elif key in (pygame.K_1, pygame.K_2, pygame.K_3):
                self.stats_view.range_key = ("all", "half", "quarter")[key - pygame.K_1]
            return

        if self.training_active:
            return
        if key == pygame.K_SPACE and self.mode in (AppMode.LIVE, AppMode.HUMAN):
            self._toggle_pause()
        elif key == pygame.K_r and self.mode in (AppMode.LIVE, AppMode.HUMAN):
            self.reset_game()
        elif key in KEY_DIRECTIONS and self.mode == AppMode.HUMAN:
            self._human_direction(KEY_DIRECTIONS[key])

    def _handle_click(self, pos: Tuple[int, int]) -> None:
        if self.modal == "statistics":
            result = self.stats_view.handle_click(pos)
            if result == "close":
                self._close_modal()
            elif result == "language":
                self.toggle_language()
            return
        if self.modal == "settings":
            result = self.settings_view.handle_click(pos)
            if result == "close":
                self._close_modal()
            elif result == "apply":
                self._try_apply_settings()
            elif result == "language":
                self.toggle_language()
            return
        for action, button in self.top_buttons.items():
            if button.hit(pos):
                self._dispatch_top(action)
                return
        for action, button in self.buttons.items():
            if button.hit(pos):
                enabled, _, _ = self._button_state(action)
                if enabled:
                    self._dispatch(action)
                return

    def _dispatch_top(self, action: str) -> None:
        if action == "minimize":
            self.minimize_window()
        elif action == "window_mode":
            self.toggle_fullscreen()
        elif action == "language":
            self.toggle_language()

    def _can_continue(self) -> bool:
        """True when Start Training should continue from the saved checkpoint.

        A checkpoint for the other network type cannot be continued, so the
        saved files are copied to a backup folder before a fresh run.
        """
        if self.training_active or not self.checkpoints.has_checkpoint():
            return False
        try:
            arch = self.checkpoints.load_checkpoint().get("architecture") or {}
        except CheckpointError:
            return True  # show the error instead of overwriting the file
        saved_grid = arch.get("network_type") == "cnn"
        if saved_grid == (self.settings.training.state_encoder == "grid"):
            return True
        source = self.checkpoints.models_dir
        backup = source / f"backup_{time.strftime('%Y%m%d_%H%M%S')}"
        for path in (self.checkpoints.checkpoint_path, self.checkpoints.model_path,
                     self.checkpoints.best_model_path):
            if path.exists():
                target = backup / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        return False

    def _dispatch(self, action: str) -> None:
        if action == "start_training":
            self.start_training(resume=self._can_continue())
        elif action == "stop_training":
            self.stop_training()
        elif action == "resume_training":
            self.start_training(resume=True)
        elif action == "live_ai":
            self._enter_live(announce=True)
        elif action == "human_play":
            self._enter_human(announce=True)
        elif action == "reset_game":
            self.reset_game()
        elif action == "pause_game":
            self._toggle_pause()
        elif action == "save_model":
            self.save_model()
        elif action == "load_model":
            self.load_model()
        elif action == "load_best_model":
            self.load_best_model()
        elif action == "view_statistics":
            self.open_statistics()
        elif action == "settings":
            self.open_settings()

    def click_button(self, action: str) -> bool:
        """Programmatic click used by tests and keyboard shortcuts."""
        state = self._button_state(action)
        if not state[0]:
            return False
        self._dispatch(action)
        return True

    def button_center(self, action: str) -> Tuple[int, int]:
        return self.buttons[action].rect.center

    # ------------------------------------------------------------------ #
    # Button states
    # ------------------------------------------------------------------ #
    def _button_state(self, action: str) -> Tuple[bool, bool, str]:
        training = self.training_active
        playing = self.mode in (AppMode.LIVE, AppMode.HUMAN) and not training
        if action == "start_training":
            return (not training, False, t("Start Training"))
        if action == "stop_training":
            stopping = self.worker is not None and self.worker.stop_requested
            return (training and not stopping, False, t("Stop Training"))
        if action == "resume_training":
            return (not training and self.checkpoints.has_checkpoint(), False, t("Resume Training"))
        if action == "live_ai":
            return (not training, self.mode == AppMode.LIVE and not training, t("Live AI"))
        if action == "human_play":
            return (not training, self.mode == AppMode.HUMAN and not training, t("Human Play"))
        if action == "reset_game":
            return (playing, False, t("Reset Game"))
        if action == "pause_game":
            return (playing, self.paused, t("Resume") if self.paused else t("Pause"))
        if action == "save_model":
            return (not training and self.agent is not None, False, t("Save Model"))
        if action == "load_model":
            return (not training, False, t("Load Model"))
        if action == "load_best_model":
            return (not training, False, t("Load Best"))
        if action == "view_statistics":
            return (not training, False, t("View Statistics"))
        if action == "settings":
            return (not training, False, t("Settings"))
        return (False, False, action)

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def _training_status(self, stats: Any) -> Tuple[str, str, Color]:
        if self.training_active and self.worker is not None:
            snapshot = self.last_training_snapshot or {}
            completed = int(snapshot.get("episodes_completed", 0))
            target = int(snapshot.get("episodes_target", self.settings.training.episodes))
            if self.worker.stop_requested:
                return (
                    t("Stopping…"),
                    t("finishing episode {completed}/{target}", completed=completed + 1, target=target),
                    COLORS["amber"],
                )
            return (
                t("Training"),
                t(
                    "run {completed}/{target} episodes",
                    completed=format_int(completed),
                    target=format_int(target),
                ),
                COLORS["accent"],
            )
        if self.last_training_status is not None:
            return self.last_training_status
        return (t("Idle"), t("no active run"), COLORS["text_secondary"])

    def _game_header(self) -> Tuple[str, Color]:
        if self.mode == AppMode.TRAINING:
            if self.worker is not None and self.worker.stop_requested:
                return t("Training · stopping…"), COLORS["amber"]
            return t("Fast training · background thread"), COLORS["accent"]
        if self.mode == AppMode.LIVE:
            speed = self.settings.playback.live_speed
            if self.paused:
                return t("Live AI · paused"), COLORS["amber"]
            tag = t("greedy policy") if self.agent is not None else t("untrained policy")
            return (
                t(
                    "Live AI · {speed} steps/s · {policy}",
                    speed=f"{speed:g}",
                    policy=tag,
                ),
                COLORS["teal"],
            )
        if self.paused:
            return t("Human Play · paused"), COLORS["amber"]
        if self.game_over_at is not None:
            return t("Human Play · episode ended"), COLORS["amber"]
        if not self.human_started:
            return t("Human Play · waiting for input"), COLORS["accent"]
        return (
            t("Human Play · {speed} steps/s", speed=f"{self.settings.playback.human_speed:g}"),
            COLORS["accent"],
        )

    def _current_overlay(self) -> Optional[Dict[str, Any]]:
        if self.mode == AppMode.TRAINING or self.modal is not None:
            return None
        game = self.env.game
        stats = self.store.snapshot()
        if self.game_over_at is not None or game.game_over:
            reason = self.game_over_reason or ("win" if game.won else "collision")
            best = max(stats.best_score, game.score)
            detail = t(
                "Score {score} · Best {best} · {steps} steps",
                score=game.score,
                best=best,
                steps=game.steps,
            )
            if reason == "win":
                title, accent, subtitle = t("Perfect Game"), COLORS["green"], t("Board filled! {detail}", detail=detail)
            elif reason == "timeout":
                title, accent, subtitle = (
                    t("Time Limit"),
                    COLORS["amber"],
                    t(
                        "No food within {limit} steps · {detail}",
                        limit=self.settings.training.max_steps_without_food,
                        detail=detail,
                    ),
                )
            else:
                title, accent, subtitle = t("Game Over"), COLORS["danger"], detail
            hint = (
                t("Next episode starting…")
                if self.mode == AppMode.LIVE
                else t("Press R or click Reset Game to play again")
            )
            return {"title": title, "subtitle": subtitle, "hint": hint, "accent": accent}
        if self.paused:
            return {
                "title": t("Paused"),
                "subtitle": t("The game is frozen — press Space or click Resume to continue"),
                "hint": t("Space or Resume"),
                "accent": COLORS["amber"],
                "icon": "pause",
            }
        if self.mode == AppMode.HUMAN and not self.human_started:
            return {
                "title": t("Human Play"),
                "subtitle": t("Use the arrow keys or W A S D to move"),
                "hint": t("Eat apples · avoid the walls and your own body"),
                "accent": COLORS["accent"],
            }
        return None

    def _build_dashboard_model(self) -> DashboardModel:
        stats = self.store.snapshot()
        training_status, training_sub, training_color = self._training_status(stats)
        if self.training_active:
            model_status = t("Training")
            model_status_sub = t(
                "checkpoint every {episodes} ep",
                episodes=format_int(self.settings.training.checkpoint_interval),
            )
            model_status_kind = "info"
        else:
            model_status = self.model_status_value
            model_status_sub = self.model_status_sub
            model_status_kind = self.model_status_kind
        model = DashboardModel(
            stats=stats,
            mode=self.mode.value,
            paused=self.paused,
            training_snapshot=self.last_training_snapshot,
            training_status=training_status,
            training_status_sub=training_sub,
            training_status_color=training_color,
            model_status=model_status,
            model_status_sub=model_status_sub,
            model_status_color=MODEL_STATUS_COLORS.get(model_status_kind, COLORS["text_secondary"]),
            device_text=self.device_text,
            message=self.message,
            message_kind=self.message_kind,
        )
        if self.training_active and self.worker is not None:
            policy: Optional[DQNAgent] = self.worker.session.agent
        else:
            policy = self._currently_running_policy()
        if policy is not None:
            model.architecture_text = self._format_architecture(policy.architecture)
            model.num_parameters = policy.num_parameters
        else:
            model.architecture_text = self._format_architecture(self._settings_architecture())
            model.num_parameters = None

        if self.mode in (AppMode.LIVE, AppMode.HUMAN) and not self.training_active:
            model.current_score = self.env.game.score
            model.current_steps = self.env.game.steps

        if self.training_active and self.last_training_snapshot is not None:
            model.epsilon = float(self.last_training_snapshot.get("epsilon", stats.epsilon))
        elif stats.total_episodes > 0:
            model.epsilon = float(stats.epsilon)
        else:
            model.epsilon = float(self.settings.training.epsilon_start)
        model.epsilon_sub = t(
            "min {minimum} · decay {decay}",
            minimum=f"{self.settings.training.epsilon_min:.3f}",
            decay=f"{self.settings.training.epsilon_decay:.3f}",
        )

        if self.mode == AppMode.LIVE and not self.training_active and self.current_q_values is not None:
            model.q_values = self.current_q_values
            model.chosen_action = self.chosen_action
        else:
            model.q_values = None
            model.chosen_action = None
        return model

    def _draw_top_bar(self, surface: pygame.Surface, mouse_pos: Tuple[int, int] = (-1, -1)) -> None:
        bar = pygame.Rect(0, 0, WINDOW_WIDTH, 64)
        pygame.draw.rect(surface, COLORS["bg_top"], bar)
        pygame.draw.line(surface, COLORS["top_border"], (0, 63), (WINDOW_WIDTH, 63), 1)

        # Logo mark: abstract snake of three blocks
        mark = pygame.Rect(20, 15, 34, 34)
        pygame.draw.rect(surface, (15, 38, 55), mark, border_radius=10)
        pygame.draw.rect(surface, (31, 86, 116), mark, width=1, border_radius=10)
        blocks = [(27, 34, COLORS["accent"]), (35, 34, COLORS["teal"]), (35, 26, COLORS["green"])]
        for bx, by, color in blocks:
            pygame.draw.rect(surface, color, (bx, by, 8, 8), border_radius=3)

        draw_text(surface, "DL SNAKE", (66, 12), size=19, bold=True, color=COLORS["text"])
        draw_text(surface, t("Deep Q-Network Lab"), (67, 37), size=10, color=COLORS["muted"])

        # Mode chip
        if self.mode == AppMode.TRAINING:
            label, color = t("FAST TRAINING"), COLORS["accent"]
            if self.worker is not None and self.worker.stop_requested:
                label, color = t("STOPPING TRAINING"), COLORS["amber"]
        elif self.mode == AppMode.LIVE:
            label, color = t("LIVE AI"), COLORS["teal"]
            if self.paused:
                label = t("{mode} · PAUSED", mode=label)
                color = COLORS["amber"]
        else:
            label, color = t("HUMAN PLAY"), COLORS["accent"]
            if self.paused:
                label = t("{mode} · PAUSED", mode=label)
                color = COLORS["amber"]
        chip_font = get_font(10, bold=True)
        chip_w = text_width(chip_font, label) + 40
        chip_rect = pygame.Rect(246, 19, chip_w, 26)
        draw_chip(surface, chip_rect, label, fg=color, bg=COLORS["chip_bg"], border=COLORS["card_border"], size=10, dot=True)

        # Top-bar controls (language switch, fullscreen/window toggle, minimize)
        self._update_top_button_labels()
        for button in self.top_buttons.values():
            button.draw(surface, mouse_pos=mouse_pos)

        # Device chip and meta, sitting to the left of the top-bar controls
        controls_left = self.top_buttons["minimize"].rect.x
        device_font = get_font(10, bold=True)
        device_w = max(56, device_font.size(self.device_text)[0] + 24)
        device_rect = pygame.Rect(controls_left - 12 - device_w, 19, device_w, 26)
        draw_chip(surface, device_rect, self.device_text, fg=COLORS["text_secondary"], bg=COLORS["chip_bg"], border=COLORS["card_border"], size=10)
        meta_text = t("Local training only · DQN v1.0")
        meta_font = get_font(10)
        meta_available = max(80, device_rect.x - 14 - (chip_rect.right + 16))
        meta_text = truncate_text(meta_text, meta_font, meta_available)
        draw_text(
            surface,
            meta_text,
            (device_rect.x - 14, 32),
            font=meta_font,
            color=COLORS["muted"],
            anchor="midright",
        )

    def _draw_controls(self, surface: pygame.Surface, mouse_pos: Tuple[int, int]) -> None:
        panel = pygame.Rect(20, 668, 600, 152)
        draw_panel(surface, panel, radius=16)
        for action, button in self.buttons.items():
            enabled, selected, label = self._button_state(action)
            button.label = label
            button.draw(surface, enabled=enabled, selected=selected, mouse_pos=mouse_pos)
        hint = self._hint_rect
        draw_text(
            surface,
            f"{t('Space · Pause')} · {t('R · Reset episode')}",
            (hint.centerx, hint.centery),
            size=8,
            color=COLORS["muted"],
            anchor="center",
        )

    def render(self) -> None:
        surface = self.screen
        mouse_pos = self._logical_mouse_pos()
        surface.blit(self._background, (0, 0))
        self._draw_top_bar(surface, mouse_pos)

        header_right, header_dot = self._game_header()
        overlay = self._current_overlay()
        training_view = None
        if self.mode == AppMode.TRAINING:
            training_view = self.last_training_snapshot or {"status": "starting"}
        self.game_view.draw(
            surface,
            game=self.env.game,
            time_s=self.time_s,
            header_right=header_right,
            status_dot_color=header_dot,
            overlay=overlay,
            training=training_view,
        )
        self._draw_controls(surface, mouse_pos)
        self.dashboard.draw(surface, self._build_dashboard_model())

        if self.modal == "statistics":
            self.stats_view.draw(surface, self._stats_records, mouse_pos)
        elif self.modal == "settings":
            self.settings_view.draw(surface, mouse_pos)

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def shutdown(self) -> None:
        if self.worker is not None:
            self.worker.request_stop()
            self.worker.join(timeout=15.0)
        try:
            self.store.save_all()
        except Exception:
            logger.exception("Could not save statistics during shutdown")
        try:
            pygame.quit()
        finally:
            clear_font_cache()

    def run(self) -> None:
        """Blocking main loop; returns after the window is closed."""
        try:
            while self.running:
                dt = min(self.clock.tick(FPS) / 1000.0, 0.25)
                for event in pygame.event.get():
                    self.handle_event(self._translate_window_event(event))
                self.update(dt)
                self.render()
                self.present()
        finally:
            self.shutdown()
