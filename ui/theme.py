"""Visual language of DL Snake: palette, fonts and layout constants."""

from __future__ import annotations

import pygame

# --------------------------------------------------------------------------- #
# Window & layout (desktop dashboard, 1360 x 840)
# --------------------------------------------------------------------------- #
WINDOW_WIDTH = 1360
WINDOW_HEIGHT = 840
FPS = 30

TOP_BAR_HEIGHT = 64
MARGIN = 20
CONTENT_TOP = 80

LEFT_COLUMN_X = 20
LEFT_COLUMN_WIDTH = 600
RIGHT_COLUMN_X = 636
RIGHT_COLUMN_WIDTH = 704

BOARD_CELL = 50
BOARD_SIZE = 500  # 10 x 10 cells
BOARD_PANEL_HEIGHT = 576
CONTROLS_PANEL_Y = 668
CONTROLS_PANEL_HEIGHT = 152

DASHBOARD_PANEL_HEIGHT = 428
MONITOR_PANEL_Y = 520
MONITOR_PANEL_HEIGHT = 300

# --------------------------------------------------------------------------- #
# Palette — dark, calm, "modern AI lab"
# --------------------------------------------------------------------------- #
COLORS = {
    "bg": (9, 13, 21),
    "bg_top": (12, 17, 27),
    "top_border": (25, 36, 53),
    "panel": (15, 22, 35),
    "panel_border": (27, 39, 57),
    "card": (19, 28, 44),
    "card_hover": (24, 35, 54),
    "card_border": (31, 46, 68),
    "divider": (27, 39, 57),
    "text": (232, 238, 248),
    "text_secondary": (150, 165, 186),
    "muted": (98, 114, 138),
    "accent": (56, 189, 248),
    "accent_hover": (125, 211, 252),
    "accent_soft": (18, 52, 74),
    "accent_border": (34, 120, 160),
    "teal": (45, 212, 191),
    "green": (52, 211, 153),
    "food": (251, 113, 133),
    "food_light": (254, 205, 211),
    "amber": (251, 191, 36),
    "violet": (167, 139, 250),
    "danger": (248, 113, 113),
    "danger_soft": (54, 24, 31),
    "danger_border": (104, 43, 54),
    "cell_dark": (13, 20, 33),
    "cell_light": (16, 26, 42),
    "chip_bg": (20, 30, 47),
    "btn_bg": (22, 32, 50),
    "btn_hover": (30, 43, 66),
    "btn_border": (38, 54, 80),
    "btn_text": (219, 228, 242),
    "disabled_bg": (17, 24, 37),
    "disabled_text": (74, 89, 111),
    "disabled_border": (25, 35, 51),
    "scrim": (4, 7, 12),
    "modal": (13, 19, 31),
    "modal_border": (33, 47, 68),
    "input_bg": (10, 16, 27),
}

VARIANT_COLORS = {
    "primary": {
        "bg": COLORS["accent"],
        "bg_hover": COLORS["accent_hover"],
        "border": COLORS["accent"],
        "text": (6, 18, 30),
    },
    "secondary": {
        "bg": COLORS["btn_bg"],
        "bg_hover": COLORS["btn_hover"],
        "border": COLORS["btn_border"],
        "text": COLORS["btn_text"],
    },
    "danger": {
        "bg": (44, 24, 32),
        "bg_hover": (66, 31, 41),
        "border": (106, 46, 58),
        "text": (252, 165, 165),
    },
    "success": {
        "bg": (17, 46, 42),
        "bg_hover": (22, 60, 54),
        "border": (31, 111, 96),
        "text": COLORS["teal"],
    },
}

from .i18n import get_language

_LATIN_FONT_NAMES = "Segoe UI, Inter, Helvetica Neue, Arial, DejaVu Sans"
_PERSIAN_FONT_NAMES = "Tahoma, Segoe UI, Arial, DejaVu Sans"
_font_cache: dict[tuple[str, int, bool], pygame.font.Font] = {}


def get_font(size: int, bold: bool = False, *, persian: bool | None = None) -> pygame.font.Font:
    """Return a cached font for the active language (requires font init).

    Persian switches to Tahoma, which has complete Persian glyph coverage and
    proper joining forms; English keeps the original Segoe UI stack.  Pass
    ``persian=True`` to force the Persian-capable face for mixed UI elements
    such as the language switch shown in the English interface.
    """
    language = "fa" if (persian is True or (persian is None and get_language() == "fa")) else "en"
    key = (language, int(size), bool(bold))
    font = _font_cache.get(key)
    if font is None:
        if not pygame.font.get_init():
            pygame.font.init()
        names = _PERSIAN_FONT_NAMES if language == "fa" else _LATIN_FONT_NAMES
        try:
            font = pygame.font.SysFont(names, int(size), bold=bool(bold))
        except Exception:  # pragma: no cover - extremely stripped environments
            font = pygame.font.Font(None, int(size))
        _font_cache[key] = font
    return font


def clear_font_cache() -> None:
    _font_cache.clear()


def mix(color_a: tuple[int, int, int], color_b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB colours."""
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(color_a, color_b))  # type: ignore[return-value]
