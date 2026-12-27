"""Settings modal: validated numeric, choice and on/off fields."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pygame

from config import ConfigError, SETTINGS_FIELDS, Settings
from .components import Button, draw_panel, draw_text, format_int, truncate_text, wrap_text
from .i18n import get_language, localize_config_error, shape_text, t
from .theme import COLORS, WINDOW_HEIGHT, WINDOW_WIDTH, get_font

LABELS: Dict[str, str] = {
    "episodes": "Episodes per session",
    "learning_rate": "Learning rate (Adam)",
    "learning_rate_decay": "Learning rate decay (per episode)",
    "learning_rate_min": "Learning rate minimum",
    "state_encoder": "State encoder",
    "double_dqn": "Double DQN",
    "gamma": "Discount factor (gamma)",
    "epsilon_start": "Epsilon start",
    "epsilon_min": "Epsilon minimum",
    "epsilon_decay": "Epsilon decay (per episode)",
    "target_update_freq": "Target network update (steps)",
    "hidden_layers": "Hidden layers",
    "neurons": "Neurons per layer",
    "replay_capacity": "Replay buffer capacity",
    "batch_size": "Batch size",
    "learning_starts": "Learning starts (warmup steps)",
    "max_steps_without_food": "Max steps without food",
    "checkpoint_interval": "Checkpoint interval (episodes)",
    "food_reward": "Food reward",
    "death_penalty": "Death penalty",
    "step_penalty": "Step penalty",
    "distance_reward": "Distance shaping (closer / farther)",
    "repeat_penalty": "Repeat-cell penalty",
    "truncation_penalty": "Truncation penalty (no food)",
    "win_reward": "Win reward (full board)",
    "live_speed": "Live AI speed (steps / second)",
    "human_speed": "Human play speed (steps / second)",
}

# Non-numeric training rows: (section, attribute, kind, choices)
EXTRA_FIELDS = (
    ("training", "state_encoder", "choice", ("features", "grid")),
    ("training", "double_dqn", "bool", ()),
)

HINT_TEXT = (
    "Every ordinary step costs step_penalty. Moving one cell closer to the apple earns "
    "distance_reward and moving away loses the same, so the agent is nudged towards food "
    "without being rewarded for merely surviving. Revisiting cells since the last apple "
    "adds repeat_penalty; exceeding max steps without food ends the episode with "
    "truncation_penalty. Apples pay food_reward and dying costs death_penalty. "
    "New values apply to the next episode or training session."
)


@dataclass
class _Row:
    section: str
    attr: str
    label: str
    minimum: float
    maximum: float
    step: float
    integer: bool
    decimals: int
    row_rect: pygame.Rect
    minus_rect: pygame.Rect
    value_rect: pygame.Rect
    plus_rect: pygame.Rect
    kind: str = "number"  # "number" | "bool" | "choice"
    choices: Tuple[str, ...] = ()


def _decimals(step: float) -> int:
    text = f"{step:.10f}".rstrip("0").rstrip(".")
    return len(text.split(".")[1]) if "." in text else 0


def format_number(value: Any, row: _Row) -> str:
    """Display formatting for a field value."""
    if row.integer:
        return format_int(int(value))
    number = float(value)
    if row.decimals <= 1:
        text = f"{number:.1f}".rstrip("0").rstrip(".")
        return text or "0"
    return f"{number:.{row.decimals}f}"


def format_plain(value: Any, row: _Row) -> str:
    """Plain editable text (no thousands separators)."""
    if row.integer:
        return str(int(value))
    number = float(value)
    if row.decimals <= 1:
        return f"{number:g}"
    return f"{number:.{row.decimals}f}"


def format_value(value: Any, row: _Row) -> str:
    """Display text for any row kind."""
    if row.kind == "bool":
        return t("On") if bool(value) else t("Off")
    if row.kind == "choice":
        if row.attr == "state_encoder":
            return t("Grid + CNN") if value == "grid" else t("Features + MLP")
        return str(value)
    return format_number(value, row)


class SettingsView:
    """Interactive modal dialog editing a working copy of :class:`Settings`.

    Mouse:
      * ``−`` / ``+`` buttons step a value.
      * Click the value box to type an exact number (Enter commits, Esc cancels).
      * Mouse wheel over a row nudges it (hold Shift for ten steps).
    """

    def __init__(self) -> None:
        self.rect = pygame.Rect(150, 40, 1060, 760)
        self.is_open = False
        self.working = Settings()
        self._error_factory = None
        self.editing: Optional[_Row] = None
        self.edit_text: str = ""
        self._replace_on_type: bool = False

        inner_left = self.rect.x + 26
        inner_right = self.rect.right - 26
        self._inner_left = inner_left
        self._inner_right = inner_right
        column_gap = 36
        col_width = (inner_right - inner_left - column_gap) // 2
        self._col_width = col_width
        col_x = {"training": inner_left, "reward": inner_left + col_width + column_gap}
        col_x["playback"] = col_x["reward"]

        self._rows: List[_Row] = []
        self._hint_rect: Optional[pygame.Rect] = None
        self._build_layout(col_x, col_width)

        footer_y = self.rect.bottom - 58
        self.apply_button = Button((inner_right - 148, footer_y, 148, 36), "Apply Settings", "apply", variant="primary", font_size=12)
        self.cancel_button = Button((inner_right - 148 - 10 - 96, footer_y, 96, 36), "Cancel", "cancel", font_size=12)
        self.defaults_button = Button((inner_left, footer_y, 160, 36), "Restore Defaults", "defaults", font_size=12)
        self.close_button = Button((self.rect.right - 24 - 34, self.rect.y + 18, 34, 34), "×", "close", font_size=15)
        self.language_button = Button(
            (self.close_button.rect.x - 10 - 96, self.rect.y + 18, 96, 34),
            "",
            "language",
            font_size=11,
        )
        self.refresh_language()

    # ------------------------------------------------------------------ #
    # Language & validation error state
    # ------------------------------------------------------------------ #
    @property
    def error(self) -> Optional[str]:
        return None if self._error_factory is None else self._error_factory()

    @error.setter
    def error(self, value: Optional[str]) -> None:
        if value is None:
            self._error_factory = None
        else:
            text = str(value)
            self._error_factory = lambda text=text: text

    def _set_error(self, template: str, label_key: Optional[str] = None, **kwargs: Any) -> None:
        def factory() -> str:
            data = dict(kwargs)
            if label_key is not None:
                data["label"] = t(label_key)
            return t(template, **data)

        self._error_factory = factory

    def _set_config_error(self, exc: BaseException) -> None:
        raw = str(exc)
        self._error_factory = lambda raw=raw: localize_config_error(raw)

    def refresh_language(self) -> None:
        self.apply_button.label = t("Apply Settings")
        self.cancel_button.label = t("Cancel")
        self.defaults_button.label = t("Restore Defaults")
        self.language_button.label = "English" if get_language() == "fa" else "فارسی"

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    def _build_layout(self, col_x: Dict[str, int], col_width: int) -> None:
        control_w = 176
        training_header_y = self.rect.y + 88
        reward_header_y = self.rect.y + 88
        self._training_header = pygame.Rect(col_x["training"], training_header_y, col_width, 20)
        self._reward_header = pygame.Rect(col_x["reward"], reward_header_y, col_width, 20)
        self._playback_header = pygame.Rect(col_x["playback"], reward_header_y, col_width, 20)
        cursor: Dict[str, int] = {
            "training": training_header_y + 28,
            "reward": reward_header_y + 28,
            "playback": reward_header_y + 28,
        }
        row_h = 31
        prev_section = None
        for section, attr, minimum, maximum, step, integer in SETTINGS_FIELDS:
            if section != prev_section:
                if section == "playback":
                    playback_header_y = cursor["reward"] + 8
                    self._playback_header = pygame.Rect(col_x["playback"], playback_header_y, col_width, 20)
                    cursor["playback"] = playback_header_y + 28
                elif section == "reward":
                    cursor["reward"] = reward_header_y + 28
                prev_section = section
            y = cursor[section]
            x = col_x[section]
            row_rect = pygame.Rect(x, y, col_width, row_h - 3)
            control_x = x + col_width - control_w
            minus_rect = pygame.Rect(control_x, y + 1, 30, 27)
            value_rect = pygame.Rect(control_x + 36, y + 1, 104, 27)
            plus_rect = pygame.Rect(control_x + 146, y + 1, 30, 27)
            self._rows.append(
                _Row(
                    section=section,
                    attr=attr,
                    label=LABELS.get(attr, attr),
                    minimum=float(minimum),
                    maximum=float(maximum),
                    step=float(step),
                    integer=bool(integer),
                    decimals=_decimals(step),
                    row_rect=row_rect,
                    minus_rect=minus_rect,
                    value_rect=value_rect,
                    plus_rect=plus_rect,
                )
            )
            cursor[section] = y + row_h
        for section, attr, kind, choices in EXTRA_FIELDS:
            y = cursor[section]
            x = col_x[section]
            row_rect = pygame.Rect(x, y, col_width, row_h - 3)
            control_x = x + col_width - control_w
            self._rows.append(
                _Row(
                    section=section,
                    attr=attr,
                    label=LABELS.get(attr, attr),
                    minimum=0.0,
                    maximum=1.0,
                    step=1.0,
                    integer=False,
                    decimals=0,
                    row_rect=row_rect,
                    minus_rect=pygame.Rect(control_x, y + 1, 30, 27),
                    value_rect=pygame.Rect(control_x + 36, y + 1, 104, 27),
                    plus_rect=pygame.Rect(control_x + 146, y + 1, 30, 27),
                    kind=kind,
                    choices=tuple(choices),
                )
            )
            cursor[section] = y + row_h
        playback_first_y = cursor["reward"] + 8 + 28
        self._hint_rect = pygame.Rect(col_x["playback"], playback_first_y + 2 * row_h + 12, col_width, 132)

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def open(self, settings: Settings) -> None:
        self.working = Settings.from_dict(settings.to_dict())
        self.error = None
        self.editing = None
        self.edit_text = ""
        self._replace_on_type = False
        self.is_open = True
        self.refresh_language()

    def close(self) -> None:
        self.is_open = False
        self.editing = None
        self.edit_text = ""
        self._replace_on_type = False
        self.error = None

    def reset_defaults(self) -> None:
        self.working = Settings()
        self.editing = None
        self.edit_text = ""
        self._replace_on_type = False
        self.error = None

    def validated(self) -> Optional[Settings]:
        """Validate the working copy; on failure remember and return ``None``."""
        try:
            self.working.validate()
        except ConfigError as exc:
            self._set_config_error(exc)
            return None
        self.error = None
        return Settings.from_dict(self.working.to_dict())

    # ------------------------------------------------------------------ #
    # Mouse handling
    # ------------------------------------------------------------------ #
    def handle_click(self, pos: Tuple[int, int]) -> Optional[str]:
        """Process a click.  Returns ``"close"``, ``"language"``, ``"apply"`` or ``None``."""
        # The language switch stays reachable even while a value editor is open.
        if self.language_button.hit(pos):
            return "language"
        if self.editing is not None:
            if self.editing.value_rect.collidepoint(pos):
                return None
            if not self.commit_edit():
                return None  # invalid text keeps the editor open; the click is consumed
        if self.close_button.hit(pos) or self.cancel_button.hit(pos):
            return "close"
        if self.apply_button.hit(pos):
            return "apply"
        if self.defaults_button.hit(pos):
            self.reset_defaults()
            return None
        for row in self._rows:
            if row.minus_rect.collidepoint(pos):
                self._nudge_row(row, -1)
                return None
            if row.plus_rect.collidepoint(pos):
                self._nudge_row(row, +1)
                return None
            if row.value_rect.collidepoint(pos):
                if row.kind == "number":
                    self.start_edit(row)
                else:
                    # Value box: advance a choice, or toggle an on/off row.
                    self._nudge_row(row, 1 if row.kind == "choice" else 0)
                return None
        return None

    def handle_scroll(self, mouse_pos: Tuple[int, int], wheel_y: int) -> bool:
        """Nudge the row under the cursor with the mouse wheel."""
        if self.editing is not None or not wheel_y:
            return False
        for row in self._rows:
            if row.row_rect.collidepoint(mouse_pos):
                multiplier = 10 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 1
                self._nudge_row(row, (1 if wheel_y > 0 else -1) * multiplier)
                return True
        return False

    # ------------------------------------------------------------------ #
    # Text editing
    # ------------------------------------------------------------------ #
    def start_edit(self, row: _Row) -> None:
        if row.kind != "number":
            return
        value = getattr(getattr(self.working, row.section), row.attr)
        self.editing = row
        self.edit_text = format_plain(value, row)
        self._replace_on_type = True
        self.error = None

    def cancel_edit(self) -> None:
        self.editing = None
        self.edit_text = ""
        self._replace_on_type = False
        self.error = None

    def handle_text_key(self, event: pygame.event.Event) -> bool:
        """Handle character input while a value editor is active.

        The existing value starts out selected: the first printable character
        typed replaces it, while Backspace edits the existing text normally.
        """
        if self.editing is None:
            return False
        character = getattr(event, "unicode", "")
        if event.key == pygame.K_BACKSPACE:
            if self._replace_on_type:
                self.edit_text = ""
                self._replace_on_type = False
            else:
                self.edit_text = self.edit_text[:-1]
            return True
        if event.key in (pygame.K_DELETE, pygame.K_HOME, pygame.K_END, pygame.K_LEFT, pygame.K_RIGHT, pygame.K_TAB):
            return True
        if character and character in "0123456789.":
            if self._replace_on_type:
                self.edit_text = character
                self._replace_on_type = False
            elif len(self.edit_text) < 16:
                self.edit_text += character
            return True
        return False

    def commit_edit(self) -> bool:
        """Validate the typed text and store it.  Returns ``True`` on success."""
        row = self.editing
        if row is None:
            return True
        text = self.edit_text.strip()
        if not text:
            self._set_error("{label}: enter a number", row.label)
            return False
        try:
            value = float(text)
        except ValueError:
            self._set_error("{label}: '{text}' is not a valid number", row.label, text=text)
            return False
        if not math.isfinite(value):
            self._set_error("{label}: value must be finite", row.label)
            return False
        if value < row.minimum or value > row.maximum:
            self._set_error(
                "{label}: enter a value between {minimum} and {maximum}",
                row.label,
                minimum=format_number(row.minimum, row),
                maximum=format_number(row.maximum, row),
            )
            return False
        section = getattr(self.working, row.section)
        previous = getattr(section, row.attr)
        candidate: Any = int(round(value)) if row.integer else round(value, 10)
        setattr(section, row.attr, candidate)
        try:
            self.working.validate()
        except ConfigError as exc:
            setattr(section, row.attr, previous)
            self._set_config_error(exc)
            return False
        self.editing = None
        self.edit_text = ""
        self._replace_on_type = False
        self.error = None
        return True

    # ------------------------------------------------------------------ #
    # Programmatic / stepper updates
    # ------------------------------------------------------------------ #
    def _nudge_row(self, row: _Row, steps: int) -> None:
        section = getattr(self.working, row.section)
        current = getattr(section, row.attr)
        previous = current
        if row.kind == "bool":
            # + turns on, − turns off, 0 toggles (value box click).
            if steps > 0:
                new_value: Any = True
            elif steps < 0:
                new_value = False
            else:
                new_value = not bool(current)
        elif row.kind == "choice":
            direction = 1 if steps > 0 else -1 if steps < 0 else 0
            if direction == 0 or not row.choices:
                return
            index = row.choices.index(current) if current in row.choices else 0
            new_value = row.choices[(index + direction) % len(row.choices)]
        else:
            value = float(current) + steps * row.step
            value = min(row.maximum, max(row.minimum, value))
            new_value = int(round(value)) if row.integer else round(value, max(row.decimals, 2) + 4)
        setattr(section, row.attr, new_value)
        try:
            self.working.validate()
            self.error = None
        except ConfigError as exc:
            setattr(section, row.attr, previous)
            self._set_config_error(exc)

    def adjust(self, attr: str, steps: int = 1) -> bool:
        """Programmatic nudge (numbers), cycle (choices) or set (bool)."""
        if self.editing is not None:
            return False
        for row in self._rows:
            if row.attr == attr:
                self._nudge_row(row, steps)
                return True
        return False

    def row_for(self, attr: str) -> Optional[_Row]:
        for row in self._rows:
            if row.attr == attr:
                return row
        return None

    # ------------------------------------------------------------------ #
    # Rendering
    # ------------------------------------------------------------------ #
    def draw(self, surface: pygame.Surface, mouse_pos: Tuple[int, int] = (-1, -1)) -> None:
        scrim = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        scrim.fill((4, 7, 12, 200))
        surface.blit(scrim, (0, 0))

        draw_panel(surface, self.rect, fill=COLORS["modal"], border=COLORS["modal_border"], radius=18, shadow=True)
        draw_text(surface, t("Settings"), (self.rect.x + 26, self.rect.y + 18), size=22, bold=True)
        draw_text(
            surface,
            t(
                "Use − / + to step, click a value to type an exact number, or scroll over a row (Shift = ×10). "
                "Validated before applying."
            ),
            (self.rect.x + 26, self.rect.y + 50),
            size=10,
            color=COLORS["muted"],
        )
        self.language_button.draw(surface, mouse_pos=mouse_pos)
        self.close_button.draw(surface, mouse_pos=mouse_pos)

        self._draw_section_header(surface, self._training_header, t("TRAINING"), t("DQN hyper-parameters"))
        self._draw_section_header(surface, self._reward_header, t("REWARD FUNCTION"), t("Reward shaping"))
        self._draw_section_header(surface, self._playback_header, t("PLAYBACK"), t("Live & human speed"))

        for row in self._rows:
            hovered = row.row_rect.collidepoint(mouse_pos)
            if hovered or row is self.editing:
                pygame.draw.rect(surface, (17, 25, 40), row.row_rect, border_radius=8)
            draw_text(
                surface,
                t(row.label),
                (row.row_rect.x + 8, row.row_rect.centery),
                size=11,
                color=COLORS["text"] if (hovered or row is self.editing) else COLORS["text_secondary"],
                anchor="midleft",
            )
            self._draw_stepper(surface, row, hovered, mouse_pos)

        hint = self._hint_rect
        if hint is not None:
            pygame.draw.rect(surface, COLORS["card"], hint, border_radius=12)
            pygame.draw.rect(surface, COLORS["card_border"], hint, width=1, border_radius=12)
            draw_text(surface, t("HOW THE REWARD WORKS"), (hint.x + 14, hint.y + 12), size=9, bold=True, color=COLORS["accent"])
            font = get_font(10)
            lines = wrap_text(t(HINT_TEXT), font, hint.width - 28)
            for index, line in enumerate(lines):
                draw_text(surface, line, (hint.x + 14, hint.y + 32 + index * 15), font=font, color=COLORS["text_secondary"])

        # Footer -------------------------------------------------------- #
        line_y = self.rect.bottom - 74
        pygame.draw.line(surface, COLORS["divider"], (self._inner_left, line_y), (self._inner_right, line_y), 1)
        self.defaults_button.draw(surface, mouse_pos=mouse_pos)
        self.cancel_button.draw(surface, mouse_pos=mouse_pos)
        self.apply_button.draw(surface, mouse_pos=mouse_pos)

        message_left = self.defaults_button.rect.right + 14
        message_width = self.cancel_button.rect.x - message_left - 12
        if self.error:
            font = get_font(10, bold=True)
            draw_text(
                surface,
                truncate_text(self.error, font, message_width),
                (message_left, self.defaults_button.rect.centery),
                font=font,
                color=COLORS["danger"],
                anchor="midleft",
            )
        else:
            draw_text(
                surface,
                t("Saved to data/settings.json when applied"),
                (message_left, self.defaults_button.rect.centery),
                size=10,
                color=COLORS["muted"],
                anchor="midleft",
            )

    # ------------------------------------------------------------------ #
    def _draw_section_header(self, surface: pygame.Surface, rect: pygame.Rect, title: str, subtitle: str) -> None:
        bar = pygame.Rect(rect.x, rect.y + 3, 3, 13)
        pygame.draw.rect(surface, COLORS["accent"], bar, border_radius=2)
        label = draw_text(surface, title, (rect.x + 11, rect.y + 2), size=10, bold=True, color=COLORS["accent"])
        sub_font = get_font(9)
        sub_surf = sub_font.render(shape_text(subtitle), True, COLORS["muted"])
        surface.blit(sub_surf, sub_surf.get_rect(midright=(rect.right, rect.y + 9)))
        line_start = label.right + 10
        line_end = rect.right - sub_surf.get_width() - 10
        if line_end > line_start:
            pygame.draw.line(surface, COLORS["divider"], (line_start, rect.y + 10), (line_end, rect.y + 10), 1)

    def _draw_stepper(self, surface: pygame.Surface, row: _Row, row_hovered: bool, mouse_pos: Tuple[int, int]) -> None:
        value = getattr(getattr(self.working, row.section), row.attr)
        active = row is self.editing or row_hovered or row.value_rect.collidepoint(mouse_pos)
        for rect, symbol in ((row.minus_rect, "−"), (row.plus_rect, "+")):
            hovered = rect.collidepoint(mouse_pos) and self.editing is None
            bg = COLORS["btn_hover"] if hovered else COLORS["btn_bg"]
            border = COLORS["accent"] if hovered else COLORS["btn_border"]
            pygame.draw.rect(surface, bg, rect, border_radius=8)
            pygame.draw.rect(surface, border, rect, width=1, border_radius=8)
            draw_text(
                surface,
                symbol,
                rect.center,
                size=15,
                bold=True,
                color=COLORS["text"] if hovered else COLORS["text_secondary"],
                anchor="center",
            )

        editing = row is self.editing
        box_bg = (12, 22, 36) if editing else COLORS["input_bg"]
        box_border = COLORS["accent"] if editing else (COLORS["accent_border"] if active else COLORS["card_border"])
        pygame.draw.rect(surface, box_bg, row.value_rect, border_radius=8)
        pygame.draw.rect(surface, box_border, row.value_rect, width=1, border_radius=8)
        if editing:
            font = get_font(12, bold=True)
            text = self.edit_text
            width = font.size(text + "0")[0]
            x = row.value_rect.centerx - width // 2
            draw_text(surface, text, (x, row.value_rect.centery), font=font, color=COLORS["text"], anchor="midleft")
            caret_x = x + font.size(text)[0] + 2
            pygame.draw.rect(surface, COLORS["accent"], (caret_x, row.value_rect.centery - 8, 2, 16))
        else:
            size = 12 if row.kind == "number" else 11
            draw_text(surface, format_value(value, row), row.value_rect.center, size=size, bold=True, color=COLORS["text"], anchor="center")
