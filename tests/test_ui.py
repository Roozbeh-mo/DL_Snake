"""Headless UI tests: App flows, modals, analytics and chart rendering.

SDL is forced to the ``dummy`` video/audio drivers in ``conftest.py`` so every
test runs without opening a real window.
"""

from __future__ import annotations

import math
import pathlib
import subprocess
import sys
import time

import numpy as np
import pygame
import pytest

from ai.model import DQNetwork
from ai.trainer import create_fresh_session
from config import RewardConfig, Settings, TrainingConfig
from storage.checkpoint_manager import CheckpointManager
from storage.json_manager import atomic_write_json
from storage.statistics_store import StatisticsStore
from ui.app import App, AppMode
from ui.i18n import get_language, has_rtl, set_language, t, translation_keys
from ui.settings_view import SettingsView
from ui.statistics import (
    CHART_KEYS,
    RANGE_OPTIONS,
    AnalyticsData,
    compute_analytics,
    render_chart_surface,
)
from ui.theme import clear_font_cache, get_font

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _click(app: App, pos) -> None:
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(int(pos[0]), int(pos[1]))))


def _key(app: App, key: int, unicode: str = "", mod: int = 0) -> None:
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=key, unicode=unicode, mod=mod))


def _type(app: App, text: str) -> None:
    for character in text:
        key = pygame.K_PERIOD if character == "." else getattr(pygame, f"K_{character}")
        _key(app, key, character)


def _frame(app: App, dt: float = 1.0 / 30.0) -> None:
    app.update(dt)
    app.render()


def _wait_training(app: App, timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    frames = 0
    while app.training_active and time.monotonic() < deadline:
        _frame(app)
        frames += 1
        time.sleep(0.002)
    assert not app.training_active, "training did not finish in time"
    _frame(app)  # one more frame so the final snapshot is rendered cleanly


def _configure_tiny_app(app: App, *, episodes: int = 5) -> None:
    cfg = app.settings.training
    cfg.episodes = episodes
    cfg.neurons = 8
    cfg.hidden_layers = 1
    cfg.learning_starts = 12
    cfg.batch_size = 8
    cfg.replay_capacity = 100
    cfg.checkpoint_interval = 2
    cfg.target_update_freq = 8
    cfg.epsilon_start = 1.0
    cfg.epsilon_min = 0.05
    cfg.epsilon_decay = 0.7
    cfg.max_steps_without_food = 20
    app.settings.playback.live_speed = 60.0
    app.settings.playback.human_speed = 30.0


@pytest.fixture()
def app(tmp_path):
    instance = App(base_dir=tmp_path / "base", seed=11)
    try:
        yield instance
    finally:
        instance.shutdown()


def _history(count: int = 40):
    records = []
    scores = [(i * 7) % 11 for i in range(count)]
    running_best = 0
    cumulative = 0
    for i in range(count):
        score = scores[i]
        running_best = max(running_best, score)
        cumulative += score
        records.append(
            {
                "episode": i + 1,
                "run": 1 + i // 20,
                "score": score,
                "steps": 10 + i,
                "epsilon": round(1.0 * 0.9**i, 6),
                "avg_score": round(cumulative / (i + 1), 4),
                "best_score": running_best,
                "loss": round(1.0 / (i + 1), 6),
                "reward": round(score * 10.0 - 3.0, 4),
                "termination": "collision" if i % 7 else "timeout",
                "timestamp": f"2026-01-01T00:00:{i:02d}+00:00",
            }
        )
    return records


# --------------------------------------------------------------------------- #
# Pure analytics & chart rendering
# --------------------------------------------------------------------------- #
def test_compute_analytics_empty_records():
    data = compute_analytics([])
    assert isinstance(data, AnalyticsData)
    assert data.count == 0 and data.total_records_available == 0
    assert data.episodes.shape == (0,) and data.scores.shape == (0,)
    assert data.rolling_avg.shape == (0,) and data.cumulative_best.shape == (0,)
    assert data.segments == []
    assert data.kpi_episodes == 0 and data.kpi_avg_score == 0.0 and data.kpi_best_score == 0
    assert data.kpi_avg_survival == 0.0 and data.kpi_final_epsilon == 0.0 and data.mean_score == 0.0
    assert compute_analytics([], "quarter").count == 0
    assert compute_analytics([], "half").count == 0
    # Non-dict entries are ignored entirely.
    assert compute_analytics([None, "x", 3]).count == 0  # type: ignore[list-item]


def test_compute_analytics_all_range_series_and_kpis():
    records = _history(40)
    data = compute_analytics(records, "all")
    assert data.range_key == "all" and data.range_start_index == 0
    assert data.count == 40
    assert data.window == 4
    assert data.episodes.tolist() == list(range(1, 41))
    expected_scores = np.array([(i * 7) % 11 for i in range(40)], dtype=float)
    assert np.allclose(data.scores, expected_scores)
    assert data.kpi_episodes == 40
    assert data.kpi_avg_score == pytest.approx(expected_scores.mean())
    assert data.kpi_best_score == int(expected_scores.max())
    assert data.kpi_avg_survival == pytest.approx(np.mean(np.arange(10, 50)))
    assert data.kpi_final_epsilon == pytest.approx(records[-1]["epsilon"])
    # Rolling average of window 4.
    assert data.rolling_x.tolist() == list(range(4, 41))
    assert data.rolling_avg.shape == (37,)
    assert data.rolling_avg[0] == pytest.approx(expected_scores[:4].mean())
    assert data.rolling_avg[-1] == pytest.approx(expected_scores[-4:].mean())
    # Best per window and cumulative best.
    assert data.rolling_best.shape == (37,)
    assert data.rolling_best[0] == pytest.approx(expected_scores[:4].max())
    assert np.all(np.diff(data.cumulative_best) >= 0)
    assert data.cumulative_best[-1] == expected_scores.max()
    # Survival rolling mean.
    steps = np.arange(10, 50, dtype=float)
    assert data.rolling_steps[0] == pytest.approx(steps[:4].mean())
    # Chronological segments: 8 equal groups of 5 episodes.
    assert len(data.segments) == 8
    for index, segment in enumerate(data.segments):
        chunk = expected_scores[index * 5 : (index + 1) * 5]
        assert segment.index == index + 1
        assert segment.episodes == 5
        assert segment.start_episode == index * 5 + 1 and segment.end_episode == index * 5 + 5
        assert segment.avg_score == pytest.approx(chunk.mean())
        assert segment.best_score == int(chunk.max())


def test_compute_analytics_range_windows():
    records = _history(40)
    half = compute_analytics(records, "half")
    assert half.range_start_index == 20 and half.count == 20 and half.total_records_available == 40
    assert half.episodes[0] == 21 and half.episodes[-1] == 40
    assert half.window == 2  # max(2, 20 // 10)
    assert half.rolling_avg.shape == (19,)
    assert half.kpi_avg_score == pytest.approx(np.mean([(i * 7) % 11 for i in range(20, 40)]))
    assert half.kpi_final_epsilon == pytest.approx(records[-1]["epsilon"])
    assert len(half.segments) == 8 and all(s.episodes == 2 or s.episodes == 3 for s in half.segments)

    quarter = compute_analytics(records, "quarter")
    assert quarter.range_start_index == 30 and quarter.count == 10
    assert quarter.episodes.tolist() == list(range(31, 41))
    assert quarter.window == 2
    assert quarter.rolling_avg.shape == (9,)

    unknown = compute_analytics(records, "nonsense")
    assert unknown.range_start_index == 0 and unknown.count == 40

    # Window is clamped to [2, 50] for longer histories.
    long_records = _history(40) * 5  # 200 records, episodes repeat but analytics does not care
    long_data = compute_analytics(long_records, "all")
    assert long_data.window == 20  # min(50, 200 // 10)
    huge = _history(40) * 20  # 800 records
    assert compute_analytics(huge, "all").window == 50
    # Tiny ranges still produce a usable window and series.
    single = compute_analytics(records[:1], "all")
    assert single.count == 1 and single.window == 1
    assert single.rolling_avg.tolist() == [single.scores[0]]
    assert len(single.segments) == 1 and single.segments[0].episodes == 1


def test_compute_analytics_tolerates_malformed_records():
    records = [
        {"episode": "bad", "score": "NaN", "steps": None, "epsilon": [], "extra": 1},
        {"score": 4, "steps": 20, "epsilon": 0.5},
        {"score": True, "steps": 12.5, "epsilon": 0.25, "episode": 3},
    ]
    data = compute_analytics(records, "all")
    assert data.count == 3
    assert data.scores.tolist() == [0.0, 4.0, 0.0]  # booleans and strings are not numeric scores
    assert data.episodes.tolist() == [1, 2, 3]  # fallback numbering when episode missing/bad
    assert data.kpi_best_score == 4
    assert data.kpi_avg_survival == pytest.approx((0 + 20 + 12.5) / 3)
    assert data.kpi_final_epsilon == pytest.approx(0.25)
    assert all(math.isfinite(value) for value in data.rolling_avg)


def test_range_options_and_chart_keys():
    assert [key for key, _ in RANGE_OPTIONS] == ["all", "half", "quarter"]
    assert set(CHART_KEYS) == {"scores", "rolling", "best", "survival", "epsilon", "segments"}


def test_all_charts_render_for_empty_and_populated_data():
    empty = compute_analytics([])
    full = compute_analytics(_history(40), "all")
    for data in (empty, full):
        for key in CHART_KEYS:
            surface = render_chart_surface(data, key, width=304, height=120)
            assert isinstance(surface, pygame.Surface)
            assert surface.get_size() == (304, 120)
            raw = pygame.image.tobytes(surface, "RGB")
            assert len(set(raw)) > 8, f"chart {key} looks blank"
    with pytest.raises(ValueError):
        render_chart_surface(full, "unknown")


# --------------------------------------------------------------------------- #
# Startup, human mode, live mode
# --------------------------------------------------------------------------- #
def test_startup_without_model_renders_human_mode(app, tmp_path):
    assert app.mode is AppMode.HUMAN
    assert app.agent is None and app.training_active is False
    assert "No trained model yet" in app.message
    assert (app.data_dir / "settings.json").exists() is False

    _frame(app)
    assert app.screen.get_size() == (1360, 840)
    assert app._current_overlay()["title"] == "Human Play"

    states = {action: app._button_state(action)[0] for action in app.buttons}
    assert states["start_training"] is True
    assert states["stop_training"] is False
    assert states["resume_training"] is False
    assert states["live_ai"] is True
    assert states["human_play"] is True
    assert states["reset_game"] is True
    assert states["pause_game"] is True
    assert states["save_model"] is False  # nothing to save yet
    assert states["load_model"] is True
    assert states["view_statistics"] is True
    assert states["settings"] is True

    assert app.click_button("save_model") is False
    assert "No trained model yet" in app.message, "a disabled button must do nothing"
    assert app.click_button("stop_training") is False
    assert app.click_button("resume_training") is False
    assert not app.checkpoints.has_model() and not app.checkpoints.has_checkpoint()
    # Calling the actions directly explains why they are unavailable.
    app.save_model()
    assert "Nothing to save" in app.message and app.message_kind == "warning"
    app.start_training(resume=True)
    assert "No training checkpoint" in app.message and app.message_kind == "warning"
    assert app.training_active is False


def test_default_window_is_resizable_and_has_window_controls(app):
    # Launching with defaults opens a resizable, minimizable window (not fullscreen).
    assert app.fullscreen is False
    assert app.window.get_flags() & pygame.RESIZABLE
    assert not (app.window.get_flags() & pygame.FULLSCREEN)
    assert app.screen.get_size() == (1360, 840)
    assert set(app.top_buttons) == {"minimize", "window_mode", "language"}
    assert app.top_buttons["window_mode"].label == "Fullscreen"
    assert app.top_buttons["language"].label == "فارسی"
    assert get_language() == "en"
    _frame(app)

    # The visible top-bar button switches to fullscreen and back.
    _click(app, app.top_buttons["window_mode"].rect.center)
    assert app.fullscreen is True
    assert app.window.get_flags() & pygame.FULLSCREEN
    assert app.top_buttons["window_mode"].label == "Windowed"
    _frame(app)
    _click(app, app.top_buttons["window_mode"].rect.center)
    assert app.fullscreen is False
    assert not (app.window.get_flags() & pygame.FULLSCREEN)
    assert app.window.get_flags() & pygame.RESIZABLE
    assert app.top_buttons["window_mode"].label == "Fullscreen"
    _frame(app)


def test_window_resize_event_updates_viewport_and_mouse_mapping(app):
    app.handle_event(pygame.event.Event(pygame.VIDEORESIZE, w=900, h=600, size=(900, 600)))
    assert app.window.get_size() == (900, 600)
    viewport = app._viewport_rect()
    assert viewport.width <= 900 and viewport.height <= 600
    assert viewport.width / viewport.height == pytest.approx(1360 / 840, rel=0.01)
    _frame(app)

    # Real window coordinates still land on the right logical control after resizing.
    canvas_pos = app.button_center("settings")
    window_pos = app._canvas_to_window(canvas_pos)
    assert app._window_to_canvas(window_pos) == pytest.approx(canvas_pos, abs=1)
    click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window_pos)
    app.handle_event(app._translate_window_event(click))
    assert app.modal == "settings"
    _key(app, pygame.K_ESCAPE)
    assert app.modal is None

    # Very small requested sizes are clamped to a usable minimum.
    app.handle_event(pygame.event.Event(pygame.VIDEORESIZE, w=120, h=90, size=(120, 90)))
    assert app.window.get_size() == (640, 400)
    _frame(app)


def test_minimize_button_iconifies_the_window(app, monkeypatch):
    calls = []
    monkeypatch.setattr(pygame.display, "iconify", lambda: calls.append(True))
    _click(app, app.top_buttons["minimize"].rect.center)
    assert calls == [True]
    # The button is also labelled in Persian when that language is active.
    app.toggle_language()
    _frame(app)
    assert app.top_buttons["minimize"].label == "—"
    assert t("Minimize") != "Minimize" and has_rtl(t("Minimize"))


def test_fullscreen_display_scales_canvas_and_maps_mouse_events(tmp_path):
    # Explicit fullscreen launch; the UI still keeps its logical 1360 x 840 canvas.
    app = App(base_dir=tmp_path / "fs_base", seed=11, fullscreen=True)
    try:
        assert app.fullscreen is True
        assert app.window.get_flags() & pygame.FULLSCREEN
        assert app.screen.get_size() == (1360, 840)

        viewport = app._viewport_rect()
        win_w, win_h = app.window.get_size()
        assert viewport.width <= win_w and viewport.height <= win_h
        assert viewport.centerx == pytest.approx(win_w / 2, abs=1)
        assert viewport.centery == pytest.approx(win_h / 2, abs=1)
        # The aspect ratio of the 1360 x 840 canvas is preserved.
        assert viewport.width / viewport.height == pytest.approx(1360 / 840, rel=0.01)

        # A mouse click arriving in real-window pixels lands on the correct button.
        canvas_pos = app.button_center("settings")
        window_pos = app._canvas_to_window(canvas_pos)
        assert app._window_to_canvas(window_pos) == pytest.approx(canvas_pos, abs=1)
        click = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=window_pos)
        app.handle_event(app._translate_window_event(click))
        assert app.modal == "settings"
        _key(app, pygame.K_ESCAPE)
        assert app.modal is None

        # Clicking in the letterbox margin (outside the canvas) never hits a control.
        assert app._window_to_canvas((win_w - 1, -100)) not in [b.rect.center for b in app.buttons.values()]
    finally:
        app.shutdown()


def test_f11_toggles_between_fullscreen_and_windowed(app):
    _frame(app)
    assert app.fullscreen is False
    assert not (app.window.get_flags() & pygame.FULLSCREEN)
    _key(app, pygame.K_F11)
    assert app.fullscreen is True
    assert app.window.get_flags() & pygame.FULLSCREEN
    _frame(app)  # still renders cleanly after the display mode switch
    _key(app, pygame.K_F11)
    assert app.fullscreen is False
    assert not (app.window.get_flags() & pygame.FULLSCREEN)
    assert app.window.get_flags() & pygame.RESIZABLE
    _frame(app)
    assert app.screen.get_size() == (1360, 840)


def test_human_mode_keyboard_pause_scoring_and_reset(app):
    # Facing RIGHT: pressing LEFT (180 degrees) is blocked with an explicit warning.
    _key(app, pygame.K_LEFT)
    assert app.human_started is False
    assert app.message_kind == "warning" and "180" in app.message

    _key(app, pygame.K_UP)
    assert app.human_started is True and app.mode is AppMode.HUMAN
    for _ in range(10):
        _frame(app)
    game = app.env.game
    assert game.steps == 3, "10 frames at 30 FPS with 8 steps/s should advance 3 cells"
    assert game.snake.head == (5, 2) and game.snake.direction.value == 3

    # Space pauses: the game must freeze and the overlay must say Paused.
    _key(app, pygame.K_SPACE)
    assert app.paused is True
    assert app._button_state("pause_game") == (True, True, "Resume")
    paused_steps = game.steps
    for _ in range(20):
        _frame(app)
    assert game.steps == paused_steps
    overlay = app._current_overlay()
    assert overlay is not None and overlay["title"] == "Paused"
    assert "paused" in app._game_header()[0].lower()
    _key(app, pygame.K_SPACE)
    assert app.paused is False

    # Place an apple in front of the head: the score increases when it is eaten.
    game.food = (5, 1)
    for _ in range(8):
        _frame(app)
    assert game.score == 1 and game.snake.length == 4
    assert app.store.snapshot().best_score == 0, "casual score is recorded when the episode ends"

    # Keep going until the snake hits the top wall.
    for _ in range(600):
        if app.game_over_at is not None:
            break
        _frame(app)
    assert app.game_over_at is not None
    assert app.game_over_reason == "collision"
    assert app.env.game.game_over and app.env.game.collision.value == "wall"
    overlay = app._current_overlay()
    assert overlay is not None and overlay["title"] == "Game Over"
    stats = app.store.snapshot()
    assert stats.best_score == 1 and stats.last_score == 1
    assert stats.total_episodes == 0, "Human Play must not pollute training counters"
    assert stats.training_runs == 0
    _frame(app)

    # R resets the episode.
    _key(app, pygame.K_r)
    assert app.mode is AppMode.HUMAN and app.human_started is False
    assert app.env.game.steps == 0 and app.env.game.score == 0 and app.game_over_at is None

    # The Reset Game button does the same.
    _key(app, pygame.K_w)
    for _ in range(4):
        _frame(app)
    assert app.env.game.steps > 0
    assert app.click_button("reset_game") is True
    assert app.env.game.steps == 0 and app.human_started is False


def test_human_mode_accepts_wasd_and_ignores_bad_input(app):
    _key(app, pygame.K_d)  # same as heading -> ignored, does not start the episode
    assert app.human_started is False
    _key(app, pygame.K_s)  # DOWN turns from RIGHT
    assert app.human_started is True
    _frame(app)
    _frame(app)
    _frame(app)
    _frame(app)
    _frame(app)
    assert app.env.game.snake.direction.value == 1
    assert app.env.game.snake.head[1] > 5
    # Keys that are not direction keys do nothing.
    _key(app, pygame.K_x)
    assert app.mode is AppMode.HUMAN


def test_live_mode_untrained_policy_pause_and_switching(app):
    assert app.click_button("live_ai") is True
    assert app.mode is AppMode.LIVE
    assert app.agent is None
    assert "untrained" in app.message.lower() and app.message_kind == "warning"
    for _ in range(12):
        _frame(app)
    assert app.current_q_values is not None and len(app.current_q_values) == 3
    assert app.chosen_action in (0, 1, 2)
    assert all(math.isfinite(value) for value in app.current_q_values)
    model = app._build_dashboard_model()
    assert model.q_values is not None and model.chosen_action == app.chosen_action
    assert model.architecture_text == "8×10×10 CNN → 128 → 128 → 3"
    assert model.num_parameters == app.untrained_agent.num_parameters

    # Pause freezes the live AI loop.
    assert app.click_button("pause_game") is True
    assert app.paused is True
    steps = app.env.game.steps
    for _ in range(20):
        _frame(app)
    assert app.env.game.steps == steps
    assert app._button_state("pause_game") == (True, True, "Resume")
    overlay = app._current_overlay()
    assert overlay is not None and overlay["title"] == "Paused"
    # Pausing blocks mode changes only through overlay? No: buttons remain usable.
    assert app.click_button("pause_game") is True
    assert app.paused is False
    _frame(app)
    assert app.env.game.steps >= steps

    # Switching back to Human Play resets the episode and unpauses.
    assert app.click_button("human_play") is True
    assert app.mode is AppMode.HUMAN and app.human_started is False and app.paused is False
    assert app.env.game.steps == 0
    assert app.current_q_values is None
    _frame(app)

    # Reset Game in live mode starts a fresh live episode.
    app.click_button("live_ai")
    for _ in range(6):
        _frame(app)
    assert app.click_button("reset_game") is True
    assert app.env.game.steps == 0 and app.mode is AppMode.LIVE


def test_live_mode_without_model_auto_restarts_after_game_over(app):
    _configure_tiny_app(app)
    app.click_button("live_ai")
    # Run until the random policy dies or times out.
    for _ in range(4000):
        if app.game_over_at is not None:
            break
        _frame(app)
    assert app.game_over_at is not None
    ended_at = app.game_over_at
    overlay = app._current_overlay()
    assert overlay is not None and overlay["title"] in {"Game Over", "Time Limit", "Perfect Game"}
    assert "Next episode starting" in overlay["hint"]
    stats = app.store.snapshot()
    assert stats.total_episodes == 0 and stats.best_score == max(stats.best_score, 0)
    # Before the delay elapses the episode is still shown as finished.
    _frame(app, 0.5)
    assert app.game_over_at == ended_at
    # After the restart delay a fresh episode starts automatically.
    for _ in range(80):
        _frame(app)
        if app.game_over_at is None:
            break
    assert app.game_over_at is None and not app.env.game.game_over
    assert app.mode is AppMode.LIVE


# --------------------------------------------------------------------------- #
# Statistics modal
# --------------------------------------------------------------------------- #
def test_statistics_modal_with_real_store_records(app):
    app.store.begin_training_run(TrainingConfig(), RewardConfig())
    scores = [1, 2, 0, 3, 4, 2, 5, 6, 3, 7, 8, 6, 9, 10, 7, 11, 12, 9, 13, 14]
    for index, score in enumerate(scores):
        app.store.record_training_episode(
            run=1,
            score=score,
            steps=20 + index,
            epsilon=round(1.0 * 0.95**index, 6),
            loss=0.5,
            reward=score * 10.0,
            won=(index == 19),
            lost=(index % 3 == 0),
            timeout=(index % 4 == 1),
        )
    app.store.save_all()

    assert app.click_button("view_statistics") is True
    assert app.modal == "statistics" and app.stats_view.is_open
    assert app.stats_view.range_key == "all"
    _frame(app)

    # Range tabs.
    _click(app, app.stats_view.tab_buttons["half"].rect.center)
    assert app.stats_view.range_key == "half"
    _frame(app)
    assert app.stats_view._data is not None and app.stats_view._data.count == 10
    _click(app, app.stats_view.tab_buttons["quarter"].rect.center)
    _frame(app)
    assert app.stats_view._data.count == 5
    _click(app, app.stats_view.tab_buttons["all"].rect.center)
    _frame(app)
    assert app.stats_view._data.count == 20
    assert app.stats_view._data.kpi_best_score == 14

    # Keyboard shortcuts: 1/2/3 switch ranges, Escape closes.
    _key(app, pygame.K_2)
    _frame(app)
    assert app.stats_view.range_key == "half"
    _key(app, pygame.K_3)
    _frame(app)
    assert app.stats_view.range_key == "quarter"
    _key(app, pygame.K_1)
    assert app.stats_view.range_key == "all"
    _key(app, pygame.K_ESCAPE)
    assert app.modal is None and not app.stats_view.is_open
    # Cached chart surfaces are dropped when the modal is opened again, then
    # rebuilt lazily on the next rendered frame (6 charts).
    assert app.click_button("view_statistics") is True
    assert app.stats_view._cache == {}
    _frame(app)
    assert len(app.stats_view._cache) == 6
    _key(app, pygame.K_ESCAPE)

    # The underlying game is frozen while a modal is open.
    app.click_button("live_ai")
    for _ in range(6):
        _frame(app)
    steps = app.env.game.steps
    app.click_button("view_statistics")
    for _ in range(10):
        _frame(app)
    assert app.env.game.steps == steps

    # Close button also works, and clicks on the scrim outside controls are ignored.
    _click(app, app.stats_view.close_button.rect.center)
    assert app.modal is None
    app.click_button("view_statistics")
    _click(app, (60, 60))  # inside panel, not on a control
    assert app.modal == "statistics"
    _key(app, pygame.K_RETURN)
    assert app.modal is None


def test_statistics_modal_empty_state_renders(app):
    assert app.click_button("view_statistics") is True
    _frame(app)
    assert app.stats_view._data is not None and app.stats_view._data.count == 0
    _click(app, app.stats_view.tab_buttons["quarter"].rect.center)
    _frame(app)
    assert app.stats_view.range_key == "quarter"
    _key(app, pygame.K_ESCAPE)
    assert app.modal is None


# --------------------------------------------------------------------------- #
# Settings modal
# --------------------------------------------------------------------------- #
def test_settings_modal_steps_typing_validation_and_apply(app, tmp_path):
    assert app.click_button("settings") is True
    assert app.modal == "settings" and app.settings_view.is_open
    view = app.settings_view
    assert view.working == app.settings
    _frame(app)

    # Mouse click on "+" and "−" steps a value.
    row = view.row_for("live_speed")
    _click(app, row.plus_rect.center)
    assert view.working.playback.live_speed == 9.0
    _click(app, row.minus_rect.center)
    _click(app, row.minus_rect.center)
    assert view.working.playback.live_speed == 7.0
    assert app.settings.playback.live_speed == 8.0, "working copy only until Apply"

    # Wheel over a row nudges it (mouse position is passed explicitly to the view).
    wheel_row = view.row_for("batch_size")
    before = view.working.training.batch_size
    assert view.handle_scroll(wheel_row.value_rect.center, 1) is True
    assert view.working.training.batch_size == before + 16

    # Click a value box and type an exact number; the first typed digit replaces the old value.
    gamma_row = view.row_for("gamma")
    _click(app, gamma_row.value_rect.center)
    assert view.editing is gamma_row
    _frame(app)
    _type(app, "0.9")
    assert view.edit_text == "0.9"
    _key(app, pygame.K_RETURN)
    assert view.editing is None and view.error is None
    assert view.working.training.gamma == 0.9

    # Out-of-range typed value: rejected, editor stays open, old value preserved.
    _click(app, gamma_row.value_rect.center)
    _type(app, "1.5")
    _key(app, pygame.K_RETURN)
    assert view.editing is gamma_row and view.error is not None and "between" in view.error
    _frame(app)
    _key(app, pygame.K_ESCAPE)  # first Escape cancels editing only
    assert view.editing is None and view.error is None and app.modal == "settings"
    assert view.working.training.gamma == 0.9

    # Non-numeric / empty input is rejected.
    _click(app, gamma_row.value_rect.center)
    _key(app, pygame.K_BACKSPACE)  # clears the pre-selected value
    _key(app, pygame.K_RETURN)
    assert view.editing is gamma_row and view.error is not None and "enter a number" in view.error
    _key(app, pygame.K_ESCAPE)

    # Cross-field validation: epsilon_min may not exceed epsilon_start.
    for _ in range(30):
        view.adjust("epsilon_start", -1)
    # It stops at 0.05: lowering it to 0.0 would violate epsilon_min (0.02) and is rolled back.
    assert view.working.training.epsilon_start == 0.05
    for _ in range(4):
        view.adjust("epsilon_min", +1)
    assert view.working.training.epsilon_min == 0.05  # the last +1 was rolled back
    assert view.error is not None and "epsilon_min" in view.error
    _frame(app)

    # Clicking a step button while editing commits the edit first (valid text here).
    _click(app, view.row_for("neurons").value_rect.center)
    _type(app, "32")
    _click(app, view.row_for("neurons").plus_rect.center)
    assert view.working.training.neurons == 48

    # Apply persists the validated settings to data/settings.json and closes the modal.
    _click(app, view.apply_button.rect.center)
    assert app.modal is None
    assert app.settings.training.gamma == 0.9
    assert app.settings.training.neurons == 48 and app.settings.training.epsilon_min == 0.05
    assert app.settings.playback.live_speed == 7.0
    assert app.message_kind == "success" and "saved" in app.message.lower()
    import json

    saved = json.loads((app.data_dir / "settings.json").read_text(encoding="utf-8"))
    assert saved["training"]["gamma"] == 0.9
    assert saved["training"]["neurons"] == 48
    assert saved["playback"]["live_speed"] == 7.0

    # Reopen: working copy starts from the applied settings. Restore Defaults resets it.
    app.click_button("settings")
    assert view.working == app.settings
    _click(app, view.defaults_button.rect.center)
    assert view.working == Settings()
    _click(app, view.cancel_button.rect.center)
    assert app.modal is None and app.settings.training.gamma == 0.9

    # Restore Defaults + Apply writes defaults back to disk.
    app.click_button("settings")
    _click(app, view.defaults_button.rect.center)
    _click(app, view.apply_button.rect.center)
    assert app.settings == Settings()
    saved = json.loads((app.data_dir / "settings.json").read_text(encoding="utf-8"))
    assert saved["training"]["gamma"] == 0.95

    # Cancel discards edits; the × close button also discards edits.
    app.click_button("settings")
    view.adjust("episodes", +1)
    assert view.working.training.episodes == 410
    _click(app, view.cancel_button.rect.center)
    assert app.modal is None and app.settings.training.episodes == 400
    app.click_button("settings")
    view.adjust("episodes", +1)
    _click(app, view.close_button.rect.center)
    assert app.modal is None and app.settings.training.episodes == 400
    # Clicking inside the modal but not on a control does not close it.
    app.click_button("settings")
    _click(app, (view.rect.x + 10, view.rect.bottom - 10))
    assert app.modal == "settings"
    _key(app, pygame.K_ESCAPE)
    assert app.modal is None


def test_settings_view_validated_returns_copy_or_none():
    view = SettingsView()
    view.open(Settings())
    result = view.validated()
    assert result == Settings() and result is not view.working
    view.working.training.episodes = 0
    assert view.validated() is None
    assert view.error is not None and "episodes" in view.error
    view.reset_defaults()
    assert view.working.training.episodes == 400 and view.error is None
    # Scroll/step operations are robust for unknown fields and zero wheel deltas.
    assert view.adjust("does_not_exist") is False
    assert view.handle_scroll(view.row_for("gamma").value_rect.center, 0) is False
    assert view.handle_scroll((0, 0), 1) is False


def test_settings_modal_edits_new_training_options(app, tmp_path):
    assert app.click_button("settings") is True
    view = app.settings_view
    encoding_row = view.row_for("state_encoder")
    double_row = view.row_for("double_dqn")
    decay_row = view.row_for("learning_rate_decay")
    minimum_row = view.row_for("learning_rate_min")
    assert all(row is not None for row in (encoding_row, double_row, decay_row, minimum_row))
    _frame(app)

    # Choice row: + / − cycle and clicking the value box advances to the next option.
    # New behaviour is the default: grid CNN, Double DQN and lr schedule on.
    assert view.working.training.state_encoder == "grid"
    assert view.working.training.double_dqn is True
    assert view.working.training.learning_rate_decay == 0.999
    assert view.working.training.learning_rate_min == 0.00005

    # Choice row: − / + cycle and clicking the value box advances to the next option.
    _click(app, encoding_row.minus_rect.center)
    assert view.working.training.state_encoder == "features"
    _click(app, encoding_row.plus_rect.center)
    assert view.working.training.state_encoder == "grid"
    _click(app, encoding_row.value_rect.center)
    assert view.working.training.state_encoder == "features" and view.editing is None

    # On/off row: + turns on, − turns off, value box toggles.
    _click(app, double_row.minus_rect.center)
    assert view.working.training.double_dqn is False
    _click(app, double_row.plus_rect.center)
    assert view.working.training.double_dqn is True
    _click(app, double_row.value_rect.center)
    assert view.working.training.double_dqn is False and view.editing is None

    # Learning-rate schedule is numeric (0.9 .. 1.0): typing exact values works.
    _click(app, decay_row.value_rect.center)
    _type(app, "0.995")
    _key(app, pygame.K_RETURN)
    assert view.editing is None and view.error is None
    assert view.working.training.learning_rate_decay == 0.995
    _click(app, minimum_row.value_rect.center)
    assert view.editing is minimum_row
    _type(app, "0.0001")
    _key(app, pygame.K_RETURN)
    assert view.editing is None and view.error is None
    assert view.working.training.learning_rate_min == 0.0001
    # Cross-field check: floor cannot exceed the initial learning rate.
    _click(app, minimum_row.value_rect.center)
    _type(app, "0.05")
    _key(app, pygame.K_RETURN)
    assert view.editing is minimum_row and view.error is not None
    assert "learning_rate_min" in view.error
    assert view.working.training.learning_rate_min == 0.0001
    _key(app, pygame.K_ESCAPE)
    assert view.editing is None and app.modal == "settings"

    _click(app, view.apply_button.rect.center)
    assert app.modal is None
    assert app.settings.training.state_encoder == "features"
    assert app.settings.training.double_dqn is False
    assert app.settings.training.learning_rate_decay == 0.995
    assert app.settings.training.learning_rate_min == 0.0001
    import json

    saved = json.loads((app.data_dir / "settings.json").read_text(encoding="utf-8"))
    assert saved["training"]["state_encoder"] == "features"
    assert saved["training"]["double_dqn"] is False
    assert saved["training"]["learning_rate_decay"] == 0.995
    assert saved["training"]["learning_rate_min"] == 0.0001

    # Restore Defaults brings back the new defaults (grid CNN, Double DQN on, ...).
    app.click_button("settings")
    _click(app, view.defaults_button.rect.center)
    assert view.working == Settings()
    assert view.working.training.state_encoder == "grid"
    assert view.working.training.double_dqn is True
    assert view.working.training.learning_rate_decay == 0.999
    assert view.working.training.learning_rate_min == 0.00005
    _click(app, view.apply_button.rect.center)
    assert app.settings == Settings()

    # Live mode with the default grid encoder uses the CNN fallback policy and matching env.
    _configure_tiny_app(app)
    app.click_button("live_ai")
    _frame(app)
    assert app.env.state_dim == 800
    assert app.untrained_agent is not None
    assert app.untrained_agent.architecture.get("network_type") == "cnn"
    # Applying the features encoder while in live mode rebuilds env and fallback.
    app.click_button("settings")
    _click(app, view.row_for("state_encoder").minus_rect.center)
    assert view.working.training.state_encoder == "features"
    _click(app, view.apply_button.rect.center)
    assert app.mode is AppMode.LIVE
    assert app.env.state_dim == 18
    _frame(app)
    assert app.untrained_agent.architecture.get("state_dim") == 18
    assert app.untrained_agent.architecture.get("network_type") is not "cnn"


def test_apply_settings_rebuilds_untrained_fallback_policy(app):
    app.click_button("live_ai")
    _frame(app)
    first_policy = app.untrained_agent
    assert first_policy is not None and first_policy.architecture["neurons"] == 128
    app.click_button("settings")
    view = app.settings_view
    for _ in range(6):  # 128 -> 32 neurons (step 16)
        view.adjust("neurons", -1)
    assert view.working.training.neurons == 32
    view.adjust("hidden_layers", -1)
    assert view.working.training.hidden_layers == 1
    _click(app, view.apply_button.rect.center)
    assert app.modal is None and app.settings.training.neurons == 32
    # The random fallback policy is rebuilt lazily with the new architecture.
    for _ in range(20):
        _frame(app)
        if app.untrained_agent is not None:
            break
    assert app.untrained_agent is not first_policy
    assert app.untrained_agent.architecture == {
        "state_dim": 800,
        "action_dim": 3,
        "hidden_layers": 1,
        "neurons": 32,
        "network_type": "cnn",
        "grid_channels": 8,
        "grid_height": 10,
        "grid_width": 10,
        "conv_layers": 2,
        "conv_channels": 16,
    }
    model = app._build_dashboard_model()
    assert model.architecture_text == "8×10×10 CNN → 32 → 3"


# --------------------------------------------------------------------------- #
# Full training flow through the UI, resume, restart
# --------------------------------------------------------------------------- #
def test_training_flow_disable_controls_stop_resume_and_restart(tmp_path):
    base = tmp_path / "base"
    app = App(base_dir=base, seed=11)
    try:
        _configure_tiny_app(app, episodes=400)
        assert app.click_button("start_training") is True
        assert app.training_active is True and app.mode is AppMode.TRAINING
        assert app.worker is not None

        # While training runs, modals and conflicting buttons are disabled.
        dashboard = app._build_dashboard_model()
        assert dashboard.model_status == "Training"
        assert dashboard.training_status == "Training"
        assert dashboard.architecture_text == "8×10×10 CNN → 8 → 3"
        assert dashboard.num_parameters == app.worker.session.agent.num_parameters
        assert app.click_button("settings") is False and app.modal is None
        assert app.click_button("view_statistics") is False and app.modal is None
        assert app.click_button("start_training") is False
        assert app.click_button("live_ai") is False
        assert app.click_button("human_play") is False
        assert app.click_button("reset_game") is False
        assert app.click_button("pause_game") is False
        assert app.click_button("save_model") is False
        assert app.click_button("load_model") is False
        assert app._button_state("resume_training")[0] is False
        _frame(app)
        _key(app, pygame.K_SPACE)  # Space does not pause training
        assert app.paused is False

        worker = app.worker
        assert app.click_button("stop_training") is True
        assert worker.stop_requested is True
        assert "Stopping" in app.message
        _frame(app)
        assert app._button_state("stop_training")[0] is False  # cannot ask twice
        _wait_training(app)

        first_summary = worker.summary
        assert first_summary is not None and first_summary.episodes_completed >= 1
        assert first_summary.stopped is True
        assert 1 <= first_summary.episodes_completed < 400
        assert app.training_active is False and app.worker is None
        assert app.mode is AppMode.LIVE
        assert app.agent is not None
        stats = app.store.snapshot()
        assert stats.total_episodes == first_summary.episodes_completed
        assert app.agent_trained_episodes == stats.total_episodes
        assert app.last_training_status[0] == "Stopped"
        assert app.model_status_value == "Trained"
        assert app.model_status_sub.startswith("dqn_model.pt")
        assert "Training stopped" in app.message and "best" in app.message
        assert stats.training_runs == 1
        for relative in (
            "data/statistics.json",
            "data/training_history.json",
            "models/dqn_model.pt",
            "models/checkpoints/dqn_checkpoint.pt",
        ):
            assert (base / relative).is_file(), relative
        assert app.checkpoints.has_checkpoint() and app.checkpoints.has_model()

        # Live AI now uses the freshly trained policy.
        for _ in range(10):
            _frame(app)
        assert app.agent is not None and app.agent_trained_episodes == stats.total_episodes
        assert app.current_q_values is not None and len(app.current_q_values) == 3
        _frame(app)

        # Buttons re-enabled after training.
        assert app._button_state("settings")[0] is True
        assert app._button_state("resume_training")[0] is True
        assert app._button_state("save_model")[0] is True

        # Resume runs `settings.training.episodes` more episodes (now 4, to stay fast).
        app.settings.training.episodes = 4
        assert app.click_button("resume_training") is True
        assert app.training_active is True and app.mode is AppMode.TRAINING
        assert "Resumed training from checkpoint" in app.message
        first_count = stats.total_episodes
        _wait_training(app)
        stats = app.store.snapshot()
        assert stats.total_episodes == first_count + 4
        assert stats.training_runs == 1, "Resume continues the same run"
        assert app.agent_trained_episodes == stats.total_episodes
        assert app.last_training_status[0] == "Completed"
        assert app.last_training_status[1] == "4/4 ep this session"
        assert "Training completed: 4/4 episodes" in app.message
        assert app.mode is AppMode.LIVE
        history = app.store.history_snapshot()
        assert len(history) == stats.total_episodes
        assert [record["run"] for record in history] == [1] * len(history)
        assert [record["episode"] for record in history] == list(range(1, len(history) + 1))

        # Save Model / Load Model round-trip with real feedback.
        assert app.click_button("save_model") is True
        assert "saved to models/dqn_model.pt" in app.message
        assert app.model_status_value == "Saved"
        assert app.click_button("load_model") is True
        assert "Model loaded from models/dqn_model.pt" in app.message
        assert app.agent_trained_episodes == stats.total_episodes

        # A newly opened Statistics / Settings modal works after training.
        assert app.click_button("view_statistics") is True
        _frame(app)
        assert app.stats_view._data is not None and app.stats_view._data.count == stats.total_episodes
        _key(app, pygame.K_ESCAPE)
        total_before_restart = stats.total_episodes
    finally:
        app.shutdown()

    # Restarting the app auto-loads the exported model and starts Live AI.
    restarted = App(base_dir=base, seed=12)
    try:
        assert restarted.mode is AppMode.LIVE
        assert restarted.agent is not None
        assert restarted.agent_trained_episodes == total_before_restart
        assert restarted.message.startswith("Loaded model")
        assert restarted.model_status_value == "Loaded"
        assert restarted.model_status_sub == f"dqn_model.pt · {total_before_restart} ep"
        _frame(restarted)
        _frame(restarted)
        assert restarted.current_q_values is not None
        assert restarted.store.snapshot().total_episodes == total_before_restart
        assert restarted.click_button("resume_training") is True
        assert restarted.training_active is True
        restarted.stop_training()
        _wait_training(restarted)
        # Resuming from the UI after a fresh episode saved a checkpoint.
        assert restarted.store.snapshot().total_episodes >= total_before_restart
    finally:
        restarted.shutdown()


def test_training_completes_normally_with_tiny_settings(tmp_path):
    base = tmp_path / "base"
    app = App(base_dir=base, seed=11)
    try:
        _configure_tiny_app(app, episodes=3)
        app.click_button("start_training")
        _wait_training(app)
        assert app.last_training_status[0] == "Completed"
        assert app.last_training_status[1] == "3/3 ep this session"
        assert "Training completed: 3/3 episodes" in app.message
        assert app.message_kind == "success"
        stats = app.store.snapshot()
        assert stats.total_episodes == 3 and stats.training_runs == 1
        assert app.model_status_value == "Trained"
        assert app.agent is not None and app.agent_trained_episodes == 3
        assert app.mode is AppMode.LIVE
        _frame(app)
    finally:
        app.shutdown()


# --------------------------------------------------------------------------- #
# Startup fallbacks: corrupt / incompatible files and corrupt settings
# --------------------------------------------------------------------------- #
def _train_files_into(base: pathlib.Path) -> int:
    """Create real data/ and models/ files in *base* using a tiny session."""
    settings = Settings()
    settings.training.episodes = 3
    settings.training.neurons = 8
    settings.training.hidden_layers = 1
    settings.training.learning_starts = 12
    settings.training.batch_size = 8
    settings.training.replay_capacity = 100
    settings.training.checkpoint_interval = 2
    settings.training.max_steps_without_food = 20
    store = StatisticsStore(base / "data")
    checkpoints = CheckpointManager(base / "models")
    session = create_fresh_session(
        settings=settings, store=store, checkpoints=checkpoints, device="cpu", seed=3
    )
    summary = session.run()
    assert summary.episodes_completed == 3 and checkpoints.has_model() and checkpoints.has_checkpoint()
    return 3


def test_startup_autoload_and_corrupt_file_fallbacks(tmp_path):
    import torch

    base = tmp_path / "base"
    total = _train_files_into(base)

    # 1) Healthy files: starts Live AI with the exported model.
    app = App(base_dir=base, seed=5)
    try:
        assert app.mode is AppMode.LIVE and app.agent is not None
        assert app.agent_trained_episodes == total
        assert app.model_status_value == "Loaded"
        assert "Loaded model" in app.message and app.message_kind == "success"
        assert app._button_state("save_model")[0] is True
        _frame(app)
        _frame(app)
        assert app.current_q_values is not None
    finally:
        app.shutdown()

    # 2) Corrupt model file: falls back to the training checkpoint.
    (base / "models" / "dqn_model.pt").write_bytes(b"corrupted model bytes")
    app = App(base_dir=base, seed=5)
    try:
        assert app.mode is AppMode.LIVE and app.agent is not None
        assert app.agent_trained_episodes == total
        assert "Loaded checkpoint" in app.message and app.message_kind == "success"
        assert app.model_status_sub.startswith("checkpoint")
        # Live AI runs greedily with epsilon_min and Q-values come from restored weights.
        assert app.agent.epsilon == pytest.approx(app.settings.training.epsilon_min)
        _frame(app)
        _frame(app)
        assert app.current_q_values is not None
    finally:
        app.shutdown()

    # 3) Corrupt checkpoint too: explicit error and Human Play fallback.
    (base / "models" / "checkpoints" / "dqn_checkpoint.pt").write_bytes(b"also broken")
    app = App(base_dir=base, seed=5)
    try:
        assert app.mode is AppMode.HUMAN and app.agent is None
        assert app.message_kind == "error"
        assert "Saved model could not be loaded" in app.message
        assert app.model_status_value == "Untrained"
        assert app._button_state("save_model")[0] is False
        _frame(app)
        assert app.click_button("load_model") is True
        assert app.message_kind == "error" and app.message.startswith("Load failed")
        _frame(app)
    finally:
        app.shutdown()

    # 4) A model with valid metadata but weights for a different architecture is
    #    rejected by the compatibility check (no checkpoint available -> Human).
    (base / "models" / "checkpoints" / "dqn_checkpoint.pt").unlink()
    payload = {
        "format_version": 1,
        "model_version": "1.0",
        "architecture": {"state_dim": 18, "action_dim": 3, "hidden_layers": 1, "neurons": 8},
        "state_dict": DQNetwork(18, 3, hidden_layers=1, neurons=16).state_dict(),
        "trained_episodes": 5,
        "saved_at": "2026-01-01T00:00:00+00:00",
    }
    torch.save(payload, base / "models" / "dqn_model.pt")
    app = App(base_dir=base, seed=5)
    try:
        assert app.mode is AppMode.HUMAN and app.agent is None
        assert app.message_kind == "error"
        assert "do not match" in app.message or "could not be loaded" in app.message
        _frame(app)
    finally:
        app.shutdown()

    # 5) Wrong model version is also rejected.
    payload["model_version"] = "2.0"
    torch.save(payload, base / "models" / "dqn_model.pt")
    app = App(base_dir=base, seed=5)
    try:
        assert app.mode is AppMode.HUMAN and app.agent is None and app.message_kind == "error"
    finally:
        app.shutdown()

    # 6) Deleting the bad files restores the normal "no model" experience.
    (base / "models" / "dqn_model.pt").unlink()
    app = App(base_dir=base, seed=5)
    try:
        assert app.mode is AppMode.HUMAN and app.agent is None
        assert app.message_kind == "info" and "No trained model yet" in app.message
    finally:
        app.shutdown()


def test_startup_with_corrupt_or_invalid_settings_restores_defaults(tmp_path):
    base = tmp_path / "base"
    settings_path = base / "data" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text("{this is not json", encoding="utf-8")

    app = App(base_dir=base, seed=5)
    try:
        assert app.settings == Settings()
        assert app.settings_warnings and "corrupt" in app.settings_warnings[0].lower()
        assert app.message_kind == "warning"
        assert "settings.json" in app.message
        assert app.mode is AppMode.HUMAN
        assert (base / "data" / "settings.json.corrupt").exists()
        _frame(app)
    finally:
        app.shutdown()

    # Valid JSON with invalid values -> rejected with a warning, defaults restored.
    atomic_write_json(settings_path, {"schema_version": 1, "training": {"episodes": 0, "gamma": 0.95}})
    app = App(base_dir=base, seed=5)
    try:
        assert app.settings == Settings()
        assert app.settings_warnings and "rejected" in app.settings_warnings[0]
        assert app.message_kind == "warning"
    finally:
        app.shutdown()

    # Valid saved settings are loaded (and shown in the settings modal).
    custom = Settings()
    custom.training.episodes = 12
    custom.playback.live_speed = 3.0
    atomic_write_json(settings_path, {"schema_version": 1, **custom.to_dict()})
    app = App(base_dir=base, seed=5)
    try:
        assert app.settings == custom
        assert app.settings_warnings == []
        app.click_button("settings")
        assert app.settings_view.working == custom
        _key(app, pygame.K_ESCAPE)
    finally:
        app.shutdown()


# --------------------------------------------------------------------------- #
# Localization (English ↔ فارسی) and real Persian rendering
# --------------------------------------------------------------------------- #
STARTUP_TEMPLATE = (
    "No trained model yet — press Start Training to teach the DQN agent, or play with arrow keys."
)


def _seed_history(app: App, count: int = 12) -> None:
    app.store.begin_training_run(TrainingConfig(), RewardConfig())
    for index in range(count):
        app.store.record_training_episode(
            run=1,
            score=index,
            steps=20 + index,
            epsilon=round(0.95**index, 6),
            loss=0.5,
            reward=index * 2.0,
            won=False,
            lost=(index % 3 == 0),
            timeout=(index % 4 == 1),
        )
    app.store.save_all()


def test_language_button_translates_ui_and_persists(app):
    import json

    assert app.language == "en" and get_language() == "en"
    _frame(app)
    english_message = app.message
    assert "No trained model yet" in english_message
    assert app._message_segments[0][0] == STARTUP_TEMPLATE
    assert app._button_state("view_statistics")[2] == "View Statistics"
    assert app.model_status_value == "Untrained"
    assert app.model_status_sub == "no model loaded"
    prefs = app.data_dir / "ui_preferences.json"
    assert not prefs.exists()

    # Click the top-bar language button: every section switches to Persian.
    _click(app, app.top_buttons["language"].rect.center)
    assert app.language == "fa" and get_language() == "fa"
    assert app.top_buttons["language"].label == "English"
    assert app.top_buttons["window_mode"].label == t("Fullscreen")
    assert t("Fullscreen") != "Fullscreen" and has_rtl(t("Fullscreen"))
    assert app.message == t(STARTUP_TEMPLATE) and app.message != english_message
    assert app.message.startswith("هنوز مدل")
    assert app._button_state("view_statistics")[2] == t("View Statistics")
    assert app._button_state("start_training")[2] == t("Start Training")
    assert app._button_state("settings")[2] == t("Settings")
    assert app._button_state("view_statistics")[2] != "View Statistics"
    assert app.model_status_value == t("Untrained") != "Untrained"
    assert app.model_status_sub == t("no model loaded")
    # Dashboard/training status descriptors resolve lazily in the active language.
    assert app._training_status(app.store.snapshot())[0] == t("Idle")
    assert app._build_dashboard_model().training_status == t("Idle")
    assert has_rtl(t("Idle"))
    assert pygame.display.get_caption()[0] == t("DL Snake · Deep Q-Network Lab")
    assert json.loads(prefs.read_text(encoding="utf-8"))["language"] == "fa"

    # Localized overlays, headers and buttons are computed at draw time.
    _key(app, pygame.K_SPACE)  # pause in Human Play
    assert app.paused is True
    assert app._current_overlay()["title"] == t("Paused")
    assert app._game_header()[0] == t("Human Play · paused")
    assert app._button_state("pause_game")[2] == t("Resume")
    _frame(app)
    _key(app, pygame.K_SPACE)
    assert app._current_overlay()["title"] == t("Human Play")
    assert app._game_header()[0] == t("Human Play · waiting for input")

    # Live AI headers/messages also switch.
    app.click_button("live_ai")
    assert app.message == t(
        "Live AI — no trained model yet: the network is untrained (random policy). Press Start Training."
    )
    assert app.message.startswith("هوش مصنوعی زنده")
    assert app._game_header()[0] == t(
        "Live AI · {speed} steps/s · {policy}", speed="8", policy=t("untrained policy")
    )
    assert app._build_dashboard_model().model_status == t("Untrained")
    assert app.model_status_sub == t("random policy")
    _frame(app)

    # F2 toggles back; the persisted preference and UI both return to English.
    _key(app, pygame.K_F2)
    assert app.language == "en"
    assert app.message == (
        "Live AI — no trained model yet: the network is untrained (random policy). Press Start Training."
    )
    assert app.top_buttons["language"].label == "فارسی"
    assert app.top_buttons["window_mode"].label == "Fullscreen"
    assert app._button_state("view_statistics")[2] == "View Statistics"
    assert app.model_status_value == "Untrained"
    assert pygame.display.get_caption()[0] == "DL Snake · Deep Q-Network Lab"
    assert json.loads(prefs.read_text(encoding="utf-8"))["language"] == "en"
    _frame(app)


def test_language_switch_inside_statistics_modal_redraws_persian_charts(app):
    _seed_history(app, count=12)
    assert app.click_button("view_statistics") is True
    _frame(app)
    assert app.modal == "statistics" and app.stats_view.is_open
    assert app.stats_view._cache_seed[0] == "en"
    assert len(app.stats_view._cache) == 6
    scores_key = next(key for key in app.stats_view._cache if key[0] == "scores")
    english_bytes = pygame.image.tobytes(app.stats_view._cache[scores_key], "RGB")
    assert app.stats_view.tab_buttons["all"].label == "All"

    # Switch language from the button inside the modal: charts are invalidated
    # and rebuilt in Persian without closing the dialog.
    _click(app, app.stats_view.language_button.rect.center)
    assert app.language == "fa" and app.modal == "statistics"
    assert app.stats_view.language_button.label == "English"
    assert app.stats_view.tab_buttons["all"].label == t("All") != "All"
    assert app.stats_view.tab_buttons["half"].label == t("Last 50%")
    assert app.stats_view.tab_buttons["quarter"].label == t("Last 25%")
    assert app.stats_view.tab_buttons["quarter"].label != "Last 25%"
    assert app.stats_view._cache == {}
    _frame(app)
    assert app.stats_view._cache_seed[0] == "fa"
    assert len(app.stats_view._cache) == 6
    persian_key = next(key for key in app.stats_view._cache if key[0] == "scores")
    persian_bytes = pygame.image.tobytes(app.stats_view._cache[persian_key], "RGB")
    assert persian_bytes != english_bytes
    assert app.stats_view._data is not None and app.stats_view._data.count == 12

    # F2 also toggles while the modal is open, keeping the modal open.
    _key(app, pygame.K_F2)
    assert app.language == "en" and app.modal == "statistics"
    assert app.stats_view.tab_buttons["all"].label == "All"
    assert app.stats_view.language_button.label == "فارسی"
    _frame(app)
    assert app.stats_view._cache_seed[0] == "en"
    _key(app, pygame.K_ESCAPE)
    assert app.modal is None


def test_language_switch_inside_settings_modal_translates_labels_and_errors(app):
    assert app.click_button("settings") is True
    view = app.settings_view
    _frame(app)
    row = view.row_for("gamma")
    _click(app, row.value_rect.center)
    _type(app, "1.5")
    _key(app, pygame.K_RETURN)
    assert view.editing is row and "between" in view.error

    # The language button inside the modal remains clickable even while editing.
    _click(app, view.language_button.rect.center)
    assert app.language == "fa" and app.modal == "settings"
    assert view.language_button.label == "English"
    assert view.apply_button.label == t("Apply Settings") != "Apply Settings"
    assert view.cancel_button.label == t("Cancel")
    assert view.defaults_button.label == t("Restore Defaults")
    assert has_rtl(view.defaults_button.label)
    assert view.row_for("gamma").label == "Discount factor (gamma)"  # key kept; translated at draw time
    # The pending validation error is re-rendered in Persian (label + message).
    assert view.editing is row
    assert "بین" in view.error and "ضریب تخفیف" in view.error
    assert "0.50" in view.error and "1.00" in view.error
    _frame(app)

    _key(app, pygame.K_ESCAPE)  # cancels the edit only
    assert view.editing is None and app.modal == "settings"
    _key(app, pygame.K_F2)  # toggles back while the modal is still open
    assert app.language == "en" and app.modal == "settings"
    assert view.apply_button.label == "Apply Settings"
    _frame(app)
    _key(app, pygame.K_ESCAPE)
    assert app.modal is None


def test_persian_ui_renders_in_all_modes_modals_and_training(app):
    app.set_language("fa")
    assert app.message == t(STARTUP_TEMPLATE) and app.message.startswith("هنوز مدل")
    _frame(app)  # Human Play (waiting for input overlay)

    # Human Play: start, pause overlay, reset message.
    _key(app, pygame.K_UP)
    assert app.human_started is True
    _key(app, pygame.K_SPACE)
    assert app._current_overlay()["title"] == "متوقف"
    _frame(app)
    _key(app, pygame.K_SPACE)
    _key(app, pygame.K_r)
    assert app.message == t("New human episode — press an arrow key or WASD to start.")
    assert app.message.startswith("اپیزود جدید انسانی")

    # Live AI (untrained policy).
    app.click_button("live_ai")
    _frame(app)
    assert app.mode is AppMode.LIVE
    assert app._game_header()[0].startswith("هوش مصنوعی زنده")

    # Statistics modal (empty state) and Settings modal.
    app.click_button("view_statistics")
    _frame(app)
    assert app.stats_view._data is not None and app.stats_view._data.count == 0
    _key(app, pygame.K_ESCAPE)
    app.click_button("settings")
    _frame(app)
    _key(app, pygame.K_ESCAPE)

    # Real background training rendered in Persian, including the training view.
    _configure_tiny_app(app, episodes=2)
    assert app.click_button("start_training") is True
    assert app.message.startswith("اجرای تازه آموزش شروع شد")
    _frame(app)
    _wait_training(app)
    assert app.last_training_status is not None and app.last_training_status[0] == t("Completed")
    assert app.last_training_status[0] != "Completed" and has_rtl(app.last_training_status[0])
    assert app.last_training_status[1] == t("{completed}/{target} ep this session", completed="2", target="2")
    assert "2/2" in app.message and app.message.startswith("آموزش تکمیل شد")
    assert app.model_status_value == t("Trained") != "Trained"
    assert app.model_status_sub == t("dqn_model.pt · {episodes} ep", episodes="2")
    assert app._build_dashboard_model().model_status == t("Trained")
    _frame(app)


def test_persisted_language_is_loaded_on_next_launch(tmp_path):
    base = tmp_path / "base"
    first = App(base_dir=base, seed=11)
    try:
        _click(first, first.top_buttons["language"].rect.center)
        assert first.language == "fa"
        _frame(first)
    finally:
        first.shutdown()

    second = App(base_dir=base, seed=11)
    try:
        assert second.language == "fa"
        assert second.top_buttons["language"].label == "English"
        assert second.message == t(STARTUP_TEMPLATE)
        assert second.model_status_value == t("Untrained") != "Untrained"
        assert second._button_state("view_statistics")[2] == t("View Statistics") != "View Statistics"
        _frame(second)
    finally:
        second.shutdown()


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def test_main_help_runs_without_starting_the_gui():
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(PROJECT_ROOT),
    )
    assert result.returncode == 0, result.stderr
    assert "DL Snake" in result.stdout and "--base-dir" in result.stdout and "--seed" in result.stdout
    assert "--windowed" in result.stdout and "--fullscreen" in result.stdout
    assert "fullscreen" in result.stdout.lower()
