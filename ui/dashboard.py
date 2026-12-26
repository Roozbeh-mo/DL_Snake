"""Right-hand dashboard: KPI cards and the live Agent Monitor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import pygame

from storage.statistics_store import ProjectStats
from .components import (
    draw_chip,
    draw_panel,
    draw_progress_bar,
    draw_text,
    format_float,
    format_int,
    truncate_text,
    wrap_text,
)
from .i18n import shape_text, t, text_width
from .theme import (
    COLORS,
    CONTENT_TOP,
    DASHBOARD_PANEL_HEIGHT,
    MONITOR_PANEL_HEIGHT,
    MONITOR_PANEL_Y,
    RIGHT_COLUMN_WIDTH,
    RIGHT_COLUMN_X,
    get_font,
    mix,
)

DASHBOARD_RECT = pygame.Rect(RIGHT_COLUMN_X, CONTENT_TOP, RIGHT_COLUMN_WIDTH, DASHBOARD_PANEL_HEIGHT)
MONITOR_RECT = pygame.Rect(RIGHT_COLUMN_X, MONITOR_PANEL_Y, RIGHT_COLUMN_WIDTH, MONITOR_PANEL_HEIGHT)

ACTION_NAMES = ("Straight", "Right", "Left")

MESSAGE_COLORS = {
    "info": COLORS["accent"],
    "success": COLORS["green"],
    "warning": COLORS["amber"],
    "error": COLORS["danger"],
    "muted": COLORS["muted"],
}


@dataclass
class DashboardModel:
    """Everything the dashboard needs for one frame (built by ``ui.app``)."""

    stats: ProjectStats = field(default_factory=ProjectStats)
    current_score: int = 0
    current_steps: int = 0
    mode: str = "human"  # "live" | "human" | "training"
    paused: bool = False
    epsilon: float = 1.0
    epsilon_sub: str = "exploration rate"
    training_snapshot: Optional[Dict[str, Any]] = None  # active or last run
    training_status: str = "Idle"
    training_status_sub: str = "no active run"
    training_status_color: Tuple[int, int, int] = COLORS["text_secondary"]
    model_status: str = "Untrained"
    model_status_sub: str = "random policy"
    model_status_color: Tuple[int, int, int] = COLORS["amber"]
    q_values: Optional[Sequence[float]] = None
    chosen_action: Optional[int] = None
    device_text: str = "CPU"
    architecture_text: str = "18 → 128 → 128 → 3"
    num_parameters: Optional[int] = None
    message: str = "Ready."
    message_kind: str = "muted"


class DashboardRenderer:
    """Draws the KPI dashboard and the Agent Monitor panel."""

    def draw(self, surface: pygame.Surface, model: DashboardModel) -> None:
        self._draw_dashboard(surface, model)
        self._draw_monitor(surface, model)

    # ------------------------------------------------------------------ #
    # KPI dashboard
    # ------------------------------------------------------------------ #
    def _draw_dashboard(self, surface: pygame.Surface, model: DashboardModel) -> None:
        panel = DASHBOARD_RECT
        draw_panel(surface, panel, radius=16)
        draw_text(surface, t("Dashboard"), (panel.x + 20, panel.y + 15), size=17, bold=True)
        draw_text(
            surface,
            t("Project metrics · persisted in data/statistics.json"),
            (panel.right - 20, panel.y + 22),
            size=10,
            color=COLORS["muted"],
            anchor="midright",
        )

        stats = model.stats
        best = max(stats.best_score, model.current_score)
        epsilon = model.epsilon
        training = model.training_snapshot
        if model.mode == "training" and training is not None:
            current_score = int(training.get("last_score", stats.last_score))
            current_steps = int(training.get("run_steps", 0))
        else:
            current_score = model.current_score
            current_steps = model.current_steps

        win_loss_value = f"{format_int(stats.total_wins)} / {format_int(stats.total_losses)}"
        if len(win_loss_value) > 12:
            win_loss_value = f"{stats.total_wins}/{stats.total_losses}"

        cards = [
            (
                t("CURRENT SCORE"),
                format_int(current_score),
                t("step {steps}", steps=format_int(current_steps)),
                COLORS["teal"],
            ),
            (t("BEST SCORE"), format_int(best), t("all-time record"), COLORS["amber"]),
            (
                t("TOTAL EPISODES"),
                format_int(stats.total_episodes),
                t("{runs} training run(s)", runs=format_int(stats.training_runs)),
                COLORS["text"],
            ),
            (t("TOTAL TRAINING STEPS"), format_int(stats.total_steps), t("environment steps"), COLORS["text"]),
            (t("AVERAGE SCORE"), format_float(stats.avg_score, 2), t("training episodes"), COLORS["accent"]),
            (
                t("AVG SURVIVAL STEPS"),
                format_float(stats.avg_survival_steps, 1),
                t("best {best} steps", best=format_int(stats.best_survival_steps)),
                COLORS["text"],
            ),
            (
                t("WIN / LOSS STATS"),
                win_loss_value,
                t(
                    "{timeouts} timeouts · {rate}% wins",
                    timeouts=format_int(stats.total_timeouts),
                    rate=f"{stats.win_rate * 100:.1f}",
                ),
                COLORS["text"],
            ),
            (t("CURRENT EPSILON"), format_float(epsilon, 3), model.epsilon_sub, COLORS["violet"]),
            (t("TRAINING STATUS"), model.training_status, model.training_status_sub, model.training_status_color),
            (t("MODEL STATUS"), model.model_status, model.model_status_sub, model.model_status_color),
        ]

        left = panel.x + 20
        top = panel.y + 54
        gap_x, gap_y = 14, 9
        card_w = (panel.width - 40 - gap_x) // 2
        card_h = 62
        for index, (label, value, sub, value_color) in enumerate(cards):
            col = index % 2
            row = index // 2
            rect = pygame.Rect(left + col * (card_w + gap_x), top + row * (card_h + gap_y), card_w, card_h)
            pygame.draw.rect(surface, COLORS["card"], rect, border_radius=11)
            pygame.draw.rect(surface, COLORS["card_border"], rect, width=1, border_radius=11)

            draw_text(surface, label, (rect.x + 14, rect.y + 10), size=9, bold=True, color=COLORS["muted"])
            sub_font = get_font(9)
            sub_text = truncate_text(str(sub), sub_font, int(card_w * 0.52))
            draw_text(surface, sub_text, (rect.right - 13, rect.y + 12), font=sub_font, color=COLORS["muted"], anchor="topright")

            value_font = get_font(21, bold=True)
            value_text = shape_text(str(value))
            if value_font.size(value_text)[0] > card_w - 28:
                value_font = get_font(17, bold=True)
            if value_font.size(value_text)[0] > card_w - 28:
                value_text = shape_text(truncate_text(str(value), value_font, card_w - 28))
            surface.blit(value_font.render(value_text, True, value_color), (rect.x + 14, rect.y + 28))

    # ------------------------------------------------------------------ #
    # Agent monitor
    # ------------------------------------------------------------------ #
    def _draw_monitor(self, surface: pygame.Surface, model: DashboardModel) -> None:
        panel = MONITOR_RECT
        draw_panel(surface, panel, radius=16)
        left = panel.x + 20
        right = panel.right - 20
        draw_text(surface, t("Agent Monitor"), (left, panel.y + 16), size=17, bold=True)

        # Header meta: architecture + parameter count + device chip
        device_font = get_font(10, bold=True)
        chip_w = max(52, device_font.size(model.device_text)[0] + 24)
        chip_rect = pygame.Rect(right - chip_w, panel.y + 16, chip_w, 21)
        draw_chip(surface, chip_rect, model.device_text, fg=COLORS["text_secondary"], bg=COLORS["chip_bg"], border=COLORS["card_border"], size=10)

        meta = model.architecture_text
        if model.num_parameters is not None:
            meta += "  ·  " + t("{params} params", params=format_int(model.num_parameters))
        meta_font = get_font(10)
        meta_available = chip_rect.x - 16 - (left + 150)
        meta = truncate_text(meta, meta_font, max(40, meta_available))
        draw_text(surface, meta, (chip_rect.x - 14, panel.y + 26), font=meta_font, color=COLORS["muted"], anchor="midright")

        pygame.draw.line(surface, COLORS["divider"], (left, panel.y + 52), (right, panel.y + 52), 1)

        # ---------------- Left block: Q-values ------------------------- #
        block_left = left
        block_right = panel.x + 318  # 636 + 318 = 954
        divider_x = panel.x + 330
        right_left = divider_x + 16
        content_top = panel.y + 64

        draw_text(surface, t("ACTION VALUES · Q(s, a)"), (block_left, content_top), size=9, bold=True, color=COLORS["muted"])
        q_values = list(model.q_values) if model.q_values is not None else None
        available = q_values is not None and len(q_values) == 3
        if available:
            low, high = min(q_values), max(q_values)
        else:
            low = high = 0.0

        bar_x = block_left + 62
        bar_w = 154
        value_right = block_right
        for index, raw_name in enumerate(ACTION_NAMES):
            name = t(raw_name)
            row_y = content_top + 28 + index * 27
            chosen = bool(available and model.chosen_action == index)
            if chosen:
                highlight = pygame.Rect(block_left - 6, row_y - 4, block_right - block_left + 12, 23)
                pygame.draw.rect(surface, (17, 40, 58), highlight, border_radius=7)
                pygame.draw.rect(surface, (32, 88, 116), highlight, width=1, border_radius=7)
            text_color = COLORS["accent_hover"] if chosen else (COLORS["text_secondary"] if available else COLORS["muted"])
            draw_text(surface, name, (block_left + (2 if chosen else 0), row_y + 6), size=11, bold=chosen, color=text_color, anchor="midleft")

            bar_rect = pygame.Rect(bar_x, row_y + 2, bar_w, 8)
            pygame.draw.rect(surface, (22, 33, 51), bar_rect, border_radius=4)
            if available:
                span = high - low
                fraction = 0.55 if span < 1e-9 else (q_values[index] - low) / span
                fraction = 0.12 + 0.88 * max(0.0, min(1.0, fraction))
                width = max(8, int(round(bar_w * fraction)))
                fill_color = COLORS["accent"] if chosen else (86, 128, 160)
                pygame.draw.rect(surface, fill_color, pygame.Rect(bar_x, row_y + 2, width, 8), border_radius=4)
                draw_text(surface, f"{q_values[index]:+.3f}", (value_right, row_y + 6), size=10, bold=chosen, color=text_color, anchor="midright")
            else:
                draw_text(surface, "—", (value_right, row_y + 6), size=10, color=COLORS["muted"], anchor="midright")

        footer_y = content_top + 122
        if available and model.chosen_action is not None:
            draw_text(surface, t("Chosen action"), (block_left, footer_y), size=10, color=COLORS["muted"])
            draw_text(surface, t(ACTION_NAMES[model.chosen_action]), (block_left + 88, footer_y - 1), size=12, bold=True, color=COLORS["accent_hover"])
            draw_text(
                surface,
                t("argmax Q · greedy policy") if model.mode == "live" else t("latest policy output"),
                (block_left, footer_y + 20),
                size=9,
                color=COLORS["muted"],
            )
        else:
            note = t("Q-values appear here while an AI agent controls the snake.")
            note_font = get_font(10)
            lines = wrap_text(note, note_font, block_right - block_left)
            for i, line in enumerate(lines):
                draw_text(surface, line, (block_left, footer_y + i * 16), font=note_font, color=COLORS["muted"])

        pygame.draw.line(surface, COLORS["divider"], (divider_x, panel.y + 64), (divider_x, panel.y + 238), 1)

        # ---------------- Right block: training run -------------------- #
        snap = model.training_snapshot or {}
        draw_text(surface, t("TRAINING RUN"), (right_left, content_top), size=9, bold=True, color=COLORS["muted"])
        run_id = snap.get("run_id")
        run_status = str(snap.get("status", "idle")) if snap else "idle"
        if run_id is not None:
            run_chip = t(
                "RUN #{run_id} · {status}",
                run_id=run_id,
                status=t(run_status).upper(),
            )
        else:
            run_chip = t("NO RUN YET")
        draw_text(surface, run_chip, (right, content_top + 4), size=9, bold=True, color=COLORS["text_secondary"], anchor="topright")

        completed = int(snap.get("episodes_completed", 0))
        target = int(snap.get("episodes_target", 0))
        fraction = (completed / target) if target > 0 else 0.0
        bar = pygame.Rect(right_left, content_top + 24, right - right_left, 8)
        draw_progress_bar(surface, bar, fraction, fill=COLORS["accent"] if run_status not in ("completed", "stopped") else COLORS["teal"])
        draw_text(
            surface,
            t(
                "{completed} / {target} episodes",
                completed=format_int(completed),
                target=format_int(target),
            ),
            (right_left, content_top + 38),
            size=10,
            color=COLORS["text_secondary"],
        )
        draw_text(surface, f"{fraction * 100:.0f}%", (right, content_top + 38), size=10, bold=True, color=COLORS["text"], anchor="topright")

        has_snap = bool(snap)
        speed = float(snap.get("speed_steps_per_sec", 0.0)) if has_snap else 0.0
        ep_min = float(snap.get("speed_episodes_per_min", 0.0)) if has_snap else 0.0
        buffer_size = int(snap.get("buffer_size", 0)) if has_snap else 0
        buffer_cap = int(snap.get("buffer_capacity", 0)) if has_snap else 0
        updates = int(snap.get("updates", 0)) if has_snap else 0
        last_loss = float(snap.get("last_loss", 0.0)) if has_snap else 0.0
        last_reward = float(snap.get("last_reward", 0.0)) if has_snap else 0.0

        metrics = [
            (
                t("SPEED"),
                t("{value} steps/s", value=format_int(round(speed))),
                t("{rate} ep/min", rate=f"{ep_min:.1f}"),
            ),
            (
                t("REPLAY BUFFER"),
                f"{format_int(buffer_size)} / {_compact(buffer_cap)}" if has_snap else "—",
                "",
            ),
            (t("GRADIENT UPDATES"), format_int(updates) if has_snap else "—", ""),
            (
                t("LAST EPISODE"),
                t("loss {loss}", loss=f"{last_loss:.4f}"),
                t("reward {reward}", reward=f"{last_reward:+.2f}"),
            ),
        ]
        cell_w = (right - right_left - 14) // 2
        for index, (label, value, extra) in enumerate(metrics):
            col = index % 2
            row = index // 2
            x = right_left + col * (cell_w + 14)
            y = content_top + 68 + row * 48
            draw_text(surface, label, (x, y), size=9, bold=True, color=COLORS["muted"])
            draw_text(surface, value, (x, y + 14), size=12, bold=True, color=COLORS["text"] if has_snap else COLORS["muted"])
            if extra:
                value_font = get_font(12, bold=True)
                extra_x = x + text_width(value_font, value) + 9
                draw_text(surface, extra, (extra_x, y + 15), size=10, color=COLORS["muted"])

        # Status line at the bottom of the panel
        line_y = panel.bottom - 38
        pygame.draw.line(surface, COLORS["divider"], (left, line_y), (right, line_y), 1)
        color = MESSAGE_COLORS.get(model.message_kind, COLORS["muted"])
        center_y = panel.bottom - 19
        pygame.draw.circle(surface, color, (left + 4, center_y), 3)
        message_font = get_font(10)
        message = truncate_text(model.message or "", message_font, right - left - 20)
        draw_text(surface, message, (left + 16, center_y), font=message_font, color=COLORS["text_secondary"], anchor="midleft")


def _compact(value: int) -> str:
    value = int(value)
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M".replace(".0M", "M")
    if value >= 10_000:
        return f"{value / 1000:.0f}k"
    if value >= 1_000:
        return f"{value / 1000:.1f}k".replace(".0k", "k")
    return str(value)
