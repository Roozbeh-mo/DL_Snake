"""Unit tests for localization, Persian shaping and translation completeness."""

from __future__ import annotations

import ast
import pathlib
import re

import pygame
import pytest

from config import ConfigError, Settings
from ui import i18n
from ui.dashboard import ACTION_NAMES
from ui.i18n import (
    LANGUAGES,
    has_rtl,
    load_language_preference,
    localize_config_error,
    missing_translation_keys,
    normalize_language,
    other_language,
    save_language_preference,
    set_language,
    shape_text,
    t,
    text_width,
    toggle_language,
    translation_keys,
)
from ui.settings_view import HINT_TEXT, LABELS
from ui.statistics import RANGE_OPTIONS

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
UI_DIR = PROJECT_ROOT / "ui"

# Keys produced by concatenated/f-string message templates in ``ui/app.py``
# that cannot be discovered by a simple literal scan.
REQUIRED_MESSAGE_KEYS = {
    "Loaded model · trained with {episodes} episodes",
    "Loaded checkpoint · trained with {episodes} episodes",
    "Loaded model · trained with {episodes} episodes. Live AI is using the greedy policy.",
    "Loaded checkpoint · trained with {episodes} episodes. Live AI is using the greedy policy.",
    " · storage warning: {error}",
}


def test_language_normalization_and_toggle():
    assert LANGUAGES == ("en", "fa")
    assert normalize_language("fa") == "fa"
    assert normalize_language("fa-IR") == "fa"
    assert normalize_language("Persian") == "fa"
    assert normalize_language("EN") == "en"
    assert normalize_language("de") == "en"
    assert normalize_language(None) == "en"

    assert set_language("fa") == "fa"
    assert i18n.get_language() == "fa"
    assert other_language() == "en"
    assert toggle_language() == "en"
    assert toggle_language() == "fa"
    assert set_language("en") == "en"


def test_translation_lookup_and_formatting():
    set_language("en")
    assert t("Settings") == "Settings"
    assert t("Unknown key stays as-is") == "Unknown key stays as-is"
    assert (
        t("Score {score} · Best {best} · {steps} steps", score=1, best=2, steps=3)
        == "Score 1 · Best 2 · 3 steps"
    )

    set_language("fa")
    assert t("Settings") != "Settings" and has_rtl(t("Settings"))
    assert (
        t("Score {score} · Best {best} · {steps} steps", score=1, best=2, steps=3)
        == "امتیاز 1 · بهترین 2 · 3 گام"
    )
    # Missing format kwargs never raise; the raw template is returned.
    assert (
        t("Score {score} · Best {best} · {steps} steps", score=1)
        == "امتیاز {score} · بهترین {best} · {steps} گام"
    )
    assert t("Unknown key stays as-is") == "Unknown key stays as-is"


def test_translation_table_is_complete_and_non_empty():
    table = i18n._TRANSLATIONS["fa"]
    assert len(table) >= 200
    for key, value in table.items():
        assert isinstance(key, str) and key.strip(), f"bad key: {key!r}"
        assert isinstance(value, str) and value.strip(), f"empty translation for {key!r}"
        assert value != key, f"untranslated value for {key!r}"
        assert has_rtl(value), f"Persian value has no Persian letters for {key!r}"


def test_persian_shaping_joins_letters_and_keeps_latin_untouched():
    assert not has_rtl("DL Snake 123")
    assert has_rtl("سلام")

    latin = "DL Snake 123"
    assert shape_text(latin) == latin

    raw = "سلام"
    shaped = shape_text(raw)
    assert shaped != raw
    # Joined presentation forms live in the Arabic Presentation Forms blocks.
    assert any(0xFB50 <= ord(ch) <= 0xFEFF for ch in shaped)

    # Mixed Persian/Latin strings are reordered RTL while Latin tokens stay whole.
    mixed = shape_text("مدل dqn_model.pt · 12 اپیزود")
    assert mixed != "مدل dqn_model.pt · 12 اپیزود"
    assert "dqn_model.pt" in mixed
    assert has_rtl(mixed)

    # Results are cached; the cache stays bounded.
    assert shape_text(raw) == shaped
    i18n._shape_cache.clear()
    for index in range(120):
        shape_text(f"سلام {index}")
    assert len(i18n._shape_cache) <= 4096


def test_text_width_measures_shaped_text():
    if not pygame.font.get_init():
        pygame.font.init()
    font = pygame.font.SysFont("Tahoma", 16)
    raw = "سلام دنیا"
    assert text_width(font, raw) == font.size(shape_text(raw))[0]
    assert text_width(font, "Hello") == font.size("Hello")[0]
    assert text_width(font, "") == 0


def test_config_errors_are_localized_with_field_names():
    bad = Settings()
    bad.training.episodes = 0
    with pytest.raises(ConfigError) as info:
        bad.training.validate()
    raw = str(info.value)
    assert "between" in raw and "episodes" in raw

    set_language("en")
    assert localize_config_error(raw) == raw

    set_language("fa")
    localized = localize_config_error(raw)
    assert localized != raw
    assert has_rtl(localized)
    assert "episodes" in localized and "0" in localized
    assert "بین" in localized and "1" in localized

    assert localize_config_error("learning_rate must be a number") == "learning_rate باید یک عدد باشد"
    assert localize_config_error("batch_size must be an integer") == "batch_size باید یک عدد صحیح باشد"
    cross = localize_config_error("epsilon_min cannot be greater than epsilon_start")
    assert "epsilon_min" in cross and "epsilon_start" in cross and has_rtl(cross)
    cross = localize_config_error("batch_size cannot be greater than replay_capacity")
    assert "batch_size" in cross and "replay_capacity" in cross and has_rtl(cross)
    unknown = "some unknown config problem"
    assert localize_config_error(unknown) == unknown


def test_language_preference_roundtrip_and_corrupt_file(tmp_path):
    path = tmp_path / "ui_preferences.json"
    assert load_language_preference(path) == "en"

    save_language_preference(path, "fa")
    assert load_language_preference(path) == "fa"
    save_language_preference(path, "en")
    assert load_language_preference(path) == "en"

    path.write_text("{broken", encoding="utf-8")
    assert load_language_preference(path) == "en"
    path.write_text('{"language": "fa-IR"}', encoding="utf-8")
    assert load_language_preference(path) == "fa"
    path.write_text('{"language": 123}', encoding="utf-8")
    assert load_language_preference(path) == "en"


def test_font_selection_switches_to_persian_capable_face(monkeypatch):
    from ui.theme import clear_font_cache, get_font

    if not pygame.font.get_init():
        pygame.font.init()
    calls: list[tuple[str, int]] = []
    real_sysfont = pygame.font.SysFont

    def spy(names, size, bold=False, italic=False):
        calls.append((names, size))
        return real_sysfont(names, size, bold=bold, italic=italic)

    monkeypatch.setattr(pygame.font, "SysFont", spy)
    clear_font_cache()
    try:
        set_language("en")
        en_font = get_font(16)
        set_language("fa")
        fa_font = get_font(16)
        assert fa_font is not en_font
        assert get_font(16) is fa_font  # cached per language
        assert len(calls) == 2
        assert calls[0][0].startswith("Segoe UI")
        assert calls[1][0].startswith("Tahoma")

        # The Persian-capable face renders shaped Persian text into real glyph pixels.
        surface = fa_font.render(shape_text("سلام"), True, (255, 255, 255))
        assert surface.get_width() > 0 and surface.get_height() > 0
        assert pygame.mask.from_surface(surface).count() > 0

        # In English the Persian font stack is still selected for RTL labels.
        set_language("en")
        clear_font_cache()
        get_font(16, persian=True)
        assert calls[-1][0].startswith("Tahoma")
    finally:
        set_language("en")
        clear_font_cache()


# --------------------------------------------------------------------------- #
# Translation-key coverage
# --------------------------------------------------------------------------- #
def _literal_t_keys() -> set[str]:
    keys: set[str] = set()
    for path in UI_DIR.glob("*.py"):
        if path.name == "i18n.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "t"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                keys.add(node.args[0].value)
    return keys


def _message_template_keys() -> set[str]:
    """Collect literal message keys passed to app/settings helpers."""
    keys: set[str] = set()
    arg_indices = {
        "set_message": (0,),
        "_set_error": (0,),
        "_set_model_status": (0, 1),
        "_set_last_training_status": (0, 1),
    }
    for filename in ("app.py", "settings_view.py"):
        tree = ast.parse((UI_DIR / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else None)
            if name not in arg_indices:
                continue
            for index in arg_indices[name]:
                if (
                    len(node.args) > index
                    and isinstance(node.args[index], ast.Constant)
                    and isinstance(node.args[index].value, str)
                ):
                    keys.add(node.args[index].value)
            # ``template = "..."`` / conditional literal templates.
    tree = ast.parse((UI_DIR / "app.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "template" for target in node.targets
        ):
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                keys.add(value.value)
            elif isinstance(value, ast.IfExp):
                for branch in (value.body, value.orelse):
                    if isinstance(branch, ast.Constant) and isinstance(branch.value, str):
                        keys.add(branch.value)
    return keys


def test_every_ui_string_key_has_a_persian_translation():
    keys = set(_literal_t_keys())
    keys |= _message_template_keys()
    keys |= REQUIRED_MESSAGE_KEYS
    keys |= set(LABELS.values())
    keys |= {label for _key, label in RANGE_OPTIONS}
    keys |= set(ACTION_NAMES)
    keys.add(HINT_TEXT)

    assert len(keys) > 150
    assert missing_translation_keys(keys) == []
    available = set(translation_keys())
    # Spot-check all major sections are represented.
    for required in (
        "DL Snake · Deep Q-Network Lab",
        "Game Board",
        "Dashboard",
        "Agent Monitor",
        "Training Analytics",
        "Settings",
        "Start Training",
        "Minimize",
        "Fullscreen",
        "Windowed",
    ):
        assert required in available, required

    # Every discovered key is a real table entry (no accidental key typos).
    assert set(REQUIRED_MESSAGE_KEYS) <= available
    assert HINT_TEXT in available
    for value in LABELS.values():
        assert value in available


def test_dynamic_runtime_keys_are_translated():
    available = set(translation_keys())
    for key in (
        "idle",
        "starting",
        "training",
        "stopping",
        "completed",
        "stopped",
        "failed",
        "Straight",
        "Left",
        "Right",
        "All",
        "Last 50%",
        "Last 25%",
        "Resume",
        "Pause",
        "Loaded",
        "Saved",
        "Trained",
        "Training",
        "Untrained",
        "Stopped",
        "Completed",
        "Failed",
        "No episodes",
    ):
        assert key in available, key
        assert re.search(r"[\u0600-\u06FF]", i18n._TRANSLATIONS["fa"][key]), key
