"""Game board panel: tiles, snake, apple, overlays and the training view."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import pygame
import pygame.gfxdraw

from game.engine import SnakeGame
from game.snake import Direction, VECTORS
from .components import (
    draw_chip,
    draw_panel,
    draw_progress_bar,
    draw_sparkline,
    draw_text,
    format_float,
    format_int,
    truncate_text,
)
from .i18n import shape_text, t, text_width
from .theme import (
    BOARD_CELL,
    COLORS,
    CONTENT_TOP,
    LEFT_COLUMN_WIDTH,
    LEFT_COLUMN_X,
    BOARD_PANEL_HEIGHT,
    get_font,
    mix,
)

PANEL_RECT = pygame.Rect(LEFT_COLUMN_X, CONTENT_TOP, LEFT_COLUMN_WIDTH, BOARD_PANEL_HEIGHT)
BOARD_RECT = pygame.Rect(70, 140, BOARD_CELL * 10, BOARD_CELL * 10)


def _aa_circle(surface: pygame.Surface, x: float, y: float, radius: float, color: Tuple[int, int, int]) -> None:
    """Anti-aliased filled circle."""
    ix, iy, ir = int(round(x)), int(round(y)), int(round(radius))
    if ir < 1:
        return
    pygame.gfxdraw.filled_circle(surface, ix, iy, ir, color)
    pygame.gfxdraw.aacircle(surface, ix, iy, ir, color)


def _translucent_round_rect(
    surface: pygame.Surface, rect: pygame.Rect, color: Tuple[int, int, int, int], radius: int
) -> None:
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(layer, color, layer.get_rect(), border_radius=radius)
    surface.blit(layer, rect.topleft)


class GameView:
    """Renders the left-hand game board for all three modes."""

    def __init__(self, cols: int = 10, rows: int = 10, cell: int = BOARD_CELL):
        self.cols = cols
        self.rows = rows
        self.cell = cell
        self.board_rect = pygame.Rect(BOARD_RECT.x, BOARD_RECT.y, cols * cell, rows * cell)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def draw(
        self,
        surface: pygame.Surface,
        *,
        game: SnakeGame,
        time_s: float,
        header_right: str,
        status_dot_color: Tuple[int, int, int] = COLORS["teal"],
        overlay: Optional[Dict[str, Any]] = None,
        training: Optional[Dict[str, Any]] = None,
    ) -> None:
        panel = PANEL_RECT
        draw_panel(surface, panel, radius=16)

        # Header -------------------------------------------------------- #
        draw_text(surface, t("Game Board"), (panel.x + 20, panel.y + 17), size=17, bold=True)
        chip = pygame.Rect(panel.x + 126, panel.y + 19, 62, 20)
        draw_chip(surface, chip, "10 × 10", fg=COLORS["text_secondary"], bg=COLORS["chip_bg"], size=10, bold=True)

        # Right side of the header: status dot + text
        font = get_font(11, bold=False)
        max_width = panel.right - 20 - (panel.x + 380)
        label = truncate_text(header_right, font, max_width)
        rendered = font.render(shape_text(label), True, COLORS["text_secondary"])
        text_rect = rendered.get_rect(midright=(panel.right - 20, panel.y + 29))
        surface.blit(rendered, text_rect)
        pygame.draw.circle(surface, status_dot_color, (text_rect.x - 10, panel.y + 29), 3)

        if training is not None:
            self._draw_training_view(surface, training, time_s)
            return

        # Coordinate labels --------------------------------------------- #
        tiny = get_font(9)
        for index in range(self.cols):
            cx = self.board_rect.x + index * self.cell + self.cell // 2
            label = tiny.render(str(index), True, COLORS["muted"])
            surface.blit(label, label.get_rect(center=(cx, self.board_rect.y - 13)))
        for index in range(self.rows):
            cy = self.board_rect.y + index * self.cell + self.cell // 2
            label = tiny.render(str(index), True, COLORS["muted"])
            surface.blit(label, label.get_rect(midright=(self.board_rect.x - 8, cy)))

        # Board ---------------------------------------------------------- #
        frame = self.board_rect.inflate(12, 12)
        pygame.draw.rect(surface, (8, 13, 23), frame, border_radius=14)
        pygame.draw.rect(surface, (24, 36, 55), frame, width=1, border_radius=14)

        cell = self.cell
        for row in range(self.rows):
            for col in range(self.cols):
                tile = pygame.Rect(
                    self.board_rect.x + col * cell + 2,
                    self.board_rect.y + row * cell + 2,
                    cell - 4,
                    cell - 4,
                )
                color = COLORS["cell_light"] if (row + col) % 2 == 0 else COLORS["cell_dark"]
                pygame.draw.rect(surface, color, tile, border_radius=7)

        if game.food is not None:
            self._draw_food(surface, game.food, time_s)
        self._draw_snake(surface, game)

        if overlay is not None:
            self._draw_overlay(surface, overlay)

    # ------------------------------------------------------------------ #
    # Food & snake
    # ------------------------------------------------------------------ #
    def _cell_center(self, position: Tuple[int, int]) -> Tuple[int, int]:
        x, y = position
        return (
            self.board_rect.x + x * self.cell + self.cell // 2,
            self.board_rect.y + y * self.cell + self.cell // 2,
        )

    def _draw_food(self, surface: pygame.Surface, position: Tuple[int, int], time_s: float) -> None:
        cx, cy = self._cell_center(position)
        pulse = 1.0 + 0.055 * math.sin(time_s * 4.6)

        glow = pygame.Surface((64, 64), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*COLORS["food"], 34), (32, 32), 24)
        pygame.draw.circle(glow, (*COLORS["food"], 26), (32, 32), 30)
        surface.blit(glow, (cx - 32, cy - 32))

        # Stem and leaf
        pygame.draw.line(surface, (134, 190, 120), (cx, cy - 10), (cx + 3, cy - 20), 2)
        leaf = pygame.Surface((14, 8), pygame.SRCALPHA)
        pygame.draw.ellipse(leaf, (74, 190, 130, 255), leaf.get_rect())
        rotated = pygame.transform.rotate(leaf, 28)
        surface.blit(rotated, rotated.get_rect(center=(cx + 9, cy - 19)))

        radius = 14.0 * pulse
        _aa_circle(surface, cx, cy + 1.5, radius, (150, 52, 76))
        _aa_circle(surface, cx, cy, radius, COLORS["food"])
        _aa_circle(surface, cx - radius * 0.32, cy - radius * 0.32, radius * 0.30, COLORS["food_light"])
        _aa_circle(surface, cx - radius * 0.42, cy - radius * 0.42, radius * 0.12, (255, 244, 246))

    def _draw_snake(self, surface: pygame.Surface, game: SnakeGame) -> None:
        body = game.snake.cells()
        count = len(body)
        cell = self.cell
        near = (52, 211, 191)
        far = (13, 116, 118)

        for index in range(count - 1, -1, -1):  # tail -> head
            x, y = body[index]
            if index == 0:
                continue
            ratio = (index - 1) / max(1, count - 2)
            color = mix(near, far, ratio)
            inset = 3.0 + 2.0 * ratio
            rect = pygame.Rect(0, 0, int(cell - inset * 2), int(cell - inset * 2))
            rect.center = self._cell_center((x, y))
            pygame.draw.rect(surface, color, rect, border_radius=12 if inset < 4 else 11)

        # Head (drawn last so it sits above the neck)
        hx, hy = body[0]
        cx, cy = self._cell_center((hx, hy))
        head_rect = pygame.Rect(0, 0, cell - 3, cell - 3)
        head_rect.center = (cx, cy)
        pygame.draw.rect(surface, COLORS["green"], head_rect, border_radius=15)
        inner = head_rect.inflate(-7, -7)
        pygame.draw.rect(surface, (110, 231, 183), inner, border_radius=12)

        dx, dy = VECTORS[int(game.snake.direction)]
        # Perpendicular vector (screen space) to place the two eyes
        px, py = -dy, dx
        eye_forward = 7.0
        eye_side = 8.2
        for side in (-1, 1):
            ex = cx + dx * eye_forward + px * eye_side * side
            ey = cy + dy * eye_forward + py * eye_side * side
            _aa_circle(surface, ex, ey, 4.6, (6, 22, 28))
            _aa_circle(surface, ex, ey, 3.5, (245, 250, 252))
            _aa_circle(surface, ex + dx * 1.5, ey + dy * 1.5, 2.0, (8, 20, 28))

    # ------------------------------------------------------------------ #
    # Overlays
    # ------------------------------------------------------------------ #
    def _draw_overlay(self, surface: pygame.Surface, overlay: Dict[str, Any]) -> None:
        rect = self.board_rect
        _translucent_round_rect(surface, rect, (6, 10, 18, 214), 10)
        accent = overlay.get("accent", COLORS["accent"])
        title = overlay.get("title", "")
        subtitle = overlay.get("subtitle", "")
        hint = overlay.get("hint", "")
        center_x = rect.centerx

        if overlay.get("icon") == "pause":
            bar_w, bar_h, gap = 8, 30, 10
            total = bar_w * 2 + gap
            top = rect.y + 170
            for i in range(2):
                bar = pygame.Rect(center_x - total // 2 + i * (bar_w + gap), top, bar_w, bar_h)
                pygame.draw.rect(surface, accent, bar, border_radius=3)

        draw_text(
            surface,
            title,
            (center_x, rect.y + 228 if overlay.get("icon") == "pause" else rect.y + 212),
            size=27,
            bold=True,
            color=COLORS["text"],
            anchor="center",
        )
        if subtitle:
            draw_text(surface, subtitle, (center_x, rect.y + 260), size=14, color=COLORS["text_secondary"], anchor="center")
        if hint:
            pill_font = get_font(11, bold=False)
            width = max(230, text_width(pill_font, hint) + 36)
            pill = pygame.Rect(0, 0, width, 32)
            pill.center = (center_x, rect.y + 312)
            pygame.draw.rect(surface, (13, 22, 35), pill, border_radius=16)
            pygame.draw.rect(surface, (34, 49, 72), pill, width=1, border_radius=16)
            draw_text(surface, hint, pill.center, size=11, color=COLORS["text_secondary"], anchor="center")

    # ------------------------------------------------------------------ #
    # Training view (replaces the board while fast training runs)
    # ------------------------------------------------------------------ #
    def _draw_training_view(self, surface: pygame.Surface, snap: Dict[str, Any], time_s: float) -> None:
        rect = self.board_rect
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(layer, (10, 16, 28, 255), layer.get_rect(), border_radius=12)
        pygame.draw.rect(layer, (28, 43, 64, 255), layer.get_rect(), width=1, border_radius=12)
        surface.blit(layer, rect.topleft)
        left = rect.x
        top = rect.y
        width = rect.width
        status = snap.get("status", "training")

        # Status chip
        if status == "stopping":
            chip_text, chip_fg, chip_bg = t("STOPPING…"), COLORS["amber"], (48, 37, 16)
        elif status == "completed":
            chip_text, chip_fg, chip_bg = t("COMPLETED"), COLORS["green"], (16, 44, 38)
        elif status == "failed":
            chip_text, chip_fg, chip_bg = t("FAILED"), COLORS["danger"], COLORS["danger_soft"]
        else:
            chip_text, chip_fg, chip_bg = t("FAST TRAINING · BACKGROUND"), COLORS["accent"], COLORS["accent_soft"]
        dot_on = status in ("training", "starting")
        dot = "● " if dot_on and int(time_s * 2) % 2 == 0 else ("● " if dot_on else "")
        chip_label = dot + chip_text
        chip_width = text_width(get_font(10, bold=True), chip_label) + 28
        chip = pygame.Rect(left + (width - chip_width) // 2, top + 26, chip_width, 24)
        draw_chip(surface, chip, chip_label, fg=chip_fg, bg=chip_bg, border=mix(chip_bg, chip_fg, 0.35), size=10)

        draw_text(surface, t("Training in background"), (left + width // 2, top + 78), size=22, bold=True, anchor="center")
        draw_text(
            surface,
            t("Headless simulation · the interface stays responsive"),
            (left + width // 2, top + 105),
            size=11,
            color=COLORS["text_secondary"],
            anchor="center",
        )

        completed = int(snap.get("episodes_completed", 0))
        target = max(1, int(snap.get("episodes_target", 1)))
        draw_text(
            surface,
            t("EPISODES THIS RUN"),
            (left + width // 2, top + 140),
            size=9,
            bold=True,
            color=COLORS["muted"],
            anchor="center",
        )
        draw_text(
            surface,
            f"{format_int(completed)} / {format_int(target)}",
            (left + width // 2, top + 172),
            size=32,
            bold=True,
            anchor="center",
        )
        bar = pygame.Rect(left + 50, top + 214, width - 100, 8)
        draw_progress_bar(surface, bar, completed / target, fill=COLORS["accent"])

        # Metric grid 2 x 3
        buffer_size = int(snap.get("buffer_size", 0))
        buffer_cap = max(1, int(snap.get("buffer_capacity", 1)))
        tiles = [
            (t("AVG SCORE"), format_float(float(snap.get("avg_score", 0.0)), 2)),
            (t("BEST SCORE"), format_int(int(snap.get("best_score", 0)))),
            (t("EPSILON"), format_float(float(snap.get("epsilon", 0.0)), 3)),
            (
                t("SPEED"),
                t(
                    "{value} steps/s",
                    value=format_int(int(round(float(snap.get("speed_steps_per_sec", 0.0))))),
                ),
            ),
            (t("RUN STEPS"), format_int(int(snap.get("run_steps", 0)))),
            (t("REPLAY BUFFER"), f"{format_int(buffer_size)} / {_compact(buffer_cap)}"),
        ]
        grid_left = left + 50
        col_width = (width - 100) // 3
        for index, (label, value) in enumerate(tiles):
            col = index % 3
            row = index // 3
            x = grid_left + col * col_width + (8 if col else 0)
            y = top + 246 + row * 58
            draw_text(surface, label, (x, y), size=9, bold=True, color=COLORS["muted"])
            draw_text(surface, value, (x, y + 16), size=18, bold=True, color=COLORS["text"])

        # Sparkline of recent scores
        spark_label_y = top + 368
        draw_text(surface, t("RECENT SCORES · LAST 60 EPISODES"), (left + 50, spark_label_y), size=9, bold=True, color=COLORS["muted"])
        spark_rect = pygame.Rect(left + 50, spark_label_y + 18, width - 100, 44)
        pygame.draw.rect(surface, (13, 21, 35), spark_rect, border_radius=8)
        pygame.draw.rect(surface, (25, 38, 57), spark_rect, width=1, border_radius=8)
        recent = snap.get("recent_scores", []) or []
        inner = spark_rect.inflate(-12, -10)
        draw_sparkline(surface, inner, recent, color=COLORS["teal"])
        if len(recent) < 2:
            draw_text(surface, t("waiting for the first episodes…"), spark_rect.center, size=10, color=COLORS["muted"], anchor="center")

        # Latest episode result: the score at which the snake died / ended.
        result_rect = pygame.Rect(left + 50, top + 438, width - 100, 30)
        result_text, result_color = training_last_episode(snap)
        if result_text is None:
            result_text = t("Waiting for the first episode to finish…")
            result_color = COLORS["muted"]
        pygame.draw.rect(surface, (13, 21, 35), result_rect, border_radius=8)
        pygame.draw.rect(surface, mix(result_color, (25, 38, 57), 0.55), result_rect, width=1, border_radius=8)
        draw_text(surface, result_text, result_rect.center, size=12, bold=True, color=result_color, anchor="center")

        # Footer status line
        error = snap.get("persistence_error")
        if status == "failed" and snap.get("error"):
            footer, footer_color = str(snap["error"]), COLORS["danger"]
        elif error:
            footer, footer_color = t("Storage warning: {error}", error=error), COLORS["amber"]
        elif status == "stopping":
            footer, footer_color = t("Stopping after the current episode — checkpoint will be saved"), COLORS["amber"]
        else:
            interval = snap.get("checkpoint_interval")
            footer = t("Checkpoint, statistics and history are saved automatically")
            if interval:
                footer = t(
                    "Checkpoint, statistics and history are saved every {interval} episodes",
                    interval=int(interval),
                )
            footer_color = COLORS["muted"]
        font = get_font(10)
        footer = truncate_text(footer, font, width - 70)
        draw_text(surface, footer, (left + width // 2, top + 484), size=10, color=footer_color, anchor="center")


def training_last_episode(snap: Dict[str, Any]) -> Tuple[Optional[str], Tuple[int, int, int]]:
    """Text and colour for the latest training episode result line."""
    episode = snap.get("last_episode")
    if not isinstance(episode, dict):
        return None, COLORS["muted"]
    score = episode.get("score", 0)
    try:
        score_text = format_int(int(score))
    except (TypeError, ValueError):
        score_text = "0"
    termination = str(episode.get("termination", "unknown"))
    if termination == "win":
        return t("Last episode: won at score {score}", score=score_text), COLORS["green"]
    if termination == "collision":
        return (
            t("Last episode: died at score {score} (collision)", score=score_text),
            COLORS["danger"],
        )
    if termination == "timeout":
        return (
            t("Last episode: ended at score {score} (time limit)", score=score_text),
            COLORS["amber"],
        )
    return t("Last episode: score {score}", score=score_text), COLORS["text_secondary"]


def _compact(value: int) -> str:
    value = int(value)
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M".replace(".0M", "M")
    if value >= 10_000:
        return f"{value / 1000:.0f}k"
    if value >= 1_000:
        return f"{value / 1000:.1f}k".replace(".0k", "k")
    return str(value)
