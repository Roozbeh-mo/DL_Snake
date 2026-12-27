"""Reusable pygame widgets: panels, buttons, text, progress bars, sparklines."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import pygame

from .i18n import has_rtl, shape_text, text_width
from .theme import COLORS, VARIANT_COLORS, get_font, mix

Color = Tuple[int, int, int]


def _font_for_text(text: str, size: int, bold: bool) -> pygame.font.Font:
    """Pick a Persian-capable font whenever *text* contains Persian letters."""
    return get_font(size, bold, persian=True) if has_rtl(text) else get_font(size, bold)


# --------------------------------------------------------------------------- #
# Text & shapes
# --------------------------------------------------------------------------- #
def draw_text(
    surface: pygame.Surface,
    text: str,
    pos: Tuple[int, int],
    *,
    size: int = 13,
    bold: bool = False,
    color: Color = COLORS["text"],
    anchor: str = "topleft",
    font: Optional[pygame.font.Font] = None,
) -> pygame.Rect:
    """Render *text* and return its bounding rect."""
    typeface = font or _font_for_text(str(text), size, bold)
    image = typeface.render(shape_text(str(text)), True, color)
    rect = image.get_rect(**{anchor: pos})
    surface.blit(image, rect)
    return rect


def draw_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    *,
    fill: Color = COLORS["panel"],
    border: Optional[Color] = COLORS["panel_border"],
    radius: int = 16,
    width: int = 1,
    shadow: bool = False,
) -> None:
    """Draw a rounded panel, optionally with a soft drop shadow."""
    if shadow:
        shadow_surface = pygame.Surface((rect.width + 24, rect.height + 28), pygame.SRCALPHA)
        pygame.draw.rect(
            shadow_surface,
            (0, 0, 0, 70),
            shadow_surface.get_rect().inflate(-16, -16).move(8, 10),
            border_radius=radius + 6,
        )
        surface.blit(shadow_surface, (rect.x - 12, rect.y - 8))
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    if border is not None and width > 0:
        pygame.draw.rect(surface, border, rect, width=width, border_radius=radius)


def draw_chip(
    surface: pygame.Surface,
    rect: pygame.Rect,
    text: str,
    *,
    fg: Color = COLORS["teal"],
    bg: Color = COLORS["chip_bg"],
    border: Optional[Color] = None,
    size: int = 10,
    bold: bool = True,
    dot: bool = False,
) -> None:
    """Small rounded badge with optional status dot."""
    pygame.draw.rect(surface, bg, rect, border_radius=rect.height // 2)
    if border is not None:
        pygame.draw.rect(surface, border, rect, width=1, border_radius=rect.height // 2)
    font = _font_for_text(text, size, bold)
    label = font.render(shape_text(text), True, fg)
    total_width = label.get_width()
    dot_space = 12 if dot else 0
    x = rect.x + (rect.width - (total_width + dot_space)) // 2
    center_y = rect.centery
    if dot:
        pygame.draw.circle(surface, fg, (x + 4, center_y), 3)
        x += dot_space
    surface.blit(label, label.get_rect(midleft=(x, center_y)))


def draw_progress_bar(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fraction: float,
    *,
    fill: Color = COLORS["accent"],
    bg: Color = (24, 35, 53),
) -> None:
    """Rounded progress bar; *fraction* is clamped to [0, 1]."""
    fraction = max(0.0, min(1.0, float(fraction)))
    radius = rect.height // 2
    pygame.draw.rect(surface, bg, rect, border_radius=radius)
    width = int(round(rect.width * fraction))
    if width > 0:
        width = max(width, rect.height)
        fill_rect = pygame.Rect(rect.x, rect.y, width, rect.height)
        pygame.draw.rect(surface, fill, fill_rect, border_radius=radius)


def draw_sparkline(
    surface: pygame.Surface,
    rect: pygame.Rect,
    values: Sequence[float],
    *,
    color: Color = COLORS["accent"],
    fill_below: bool = True,
) -> None:
    """Minimal line chart for recent per-episode scores."""
    if not values:
        return
    top = max(1.0, float(max(values)))
    count = len(values)
    points = []
    for index, value in enumerate(values):
        x = rect.x + (index / max(1, count - 1)) * rect.width if count > 1 else rect.centerx
        y = rect.bottom - (float(value) / top) * rect.height
        points.append((int(round(x)), int(round(y))))
    if count >= 2 and fill_below:
        shade = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        polygon = [(points[0][0] - rect.x, rect.height)]
        polygon += [(px - rect.x, py - rect.y) for px, py in points]
        polygon += [(points[-1][0] - rect.x, rect.height)]
        pygame.draw.polygon(shade, (*color, 26), polygon)
        surface.blit(shade, rect.topleft)
    if count >= 2:
        pygame.draw.lines(surface, color, False, points, 2)
    pygame.draw.circle(surface, color, points[-1], 3)


# --------------------------------------------------------------------------- #
# Button
# --------------------------------------------------------------------------- #
class Button:
    """Clickable button identified by an ``action`` string."""

    def __init__(
        self,
        rect: pygame.Rect | Tuple[int, int, int, int],
        label: str,
        action: str,
        *,
        variant: str = "secondary",
        font_size: int = 11,
        selected: bool = False,
    ):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.action = action
        self.variant = variant
        self.font_size = font_size
        self.selected = selected

    # -- state helpers -------------------------------------------------- #
    def hovered(self, mouse_pos: Tuple[int, int]) -> bool:
        return self.rect.collidepoint(mouse_pos)

    def hit(self, pos: Tuple[int, int]) -> bool:
        return self.rect.collidepoint(pos)

    # -- drawing -------------------------------------------------------- #
    def draw(
        self,
        surface: pygame.Surface,
        *,
        enabled: bool = True,
        selected: bool = False,
        mouse_pos: Tuple[int, int] = (-1, -1),
    ) -> None:
        colors = VARIANT_COLORS.get(self.variant, VARIANT_COLORS["secondary"])
        hover = enabled and self.rect.collidepoint(mouse_pos)
        radius = 9

        if not enabled:
            bg, border, fg = COLORS["disabled_bg"], COLORS["disabled_border"], COLORS["disabled_text"]
        elif selected:
            bg = mix(COLORS["card"], COLORS["accent"], 0.16)
            border = COLORS["accent"]
            fg = COLORS["accent_hover"]
        elif self.variant == "primary":
            bg = colors["bg_hover"] if hover else colors["bg"]
            border = colors["border"]
            fg = colors["text"]
        else:
            bg = colors["bg_hover"] if hover else colors["bg"]
            border = colors["border"]
            if hover and self.variant == "secondary":
                fg = COLORS["text"]
            else:
                fg = colors["text"]

        pygame.draw.rect(surface, bg, self.rect, border_radius=radius)
        pygame.draw.rect(surface, border, self.rect, width=1, border_radius=radius)

        font = _font_for_text(self.label, self.font_size, True)
        rendered_label = shape_text(self.label)
        label = font.render(rendered_label, True, fg)
        if label.get_width() > self.rect.width - 10:
            font = _font_for_text(self.label, max(9, self.font_size - 1), True)
            label = font.render(rendered_label, True, fg)
        surface.blit(label, label.get_rect(center=self.rect.center))


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def format_int(value: float | int) -> str:
    return f"{int(round(value)):,}"


def format_float(value: float, digits: int = 2) -> str:
    if value != value:  # NaN guard
        return "—"
    return f"{value:.{digits}f}"


def truncate_text(text: str, font: pygame.font.Font, max_width: int) -> str:
    """Shorten *text* with an ellipsis so that it fits *max_width* pixels."""
    text = str(text)
    if text_width(font, text) <= max_width:
        return text
    ellipsis = "…"
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if text_width(font, text[:mid].rstrip() + ellipsis) <= max_width:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + ellipsis


def wrap_text(text: str, font: pygame.font.Font, max_width: int) -> list[str]:
    """Greedy word wrap used by hint boxes."""
    words = str(text).split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if text_width(font, candidate) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines
