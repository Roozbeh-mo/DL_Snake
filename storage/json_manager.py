"""Durable storage primitives: atomic JSON writes, tolerant reads, settings."""

from __future__ import annotations

import copy
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, List, Optional, Tuple

from config import ConfigError, Settings

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def atomic_write_json(path: str | Path, data: Any, *, indent: int = 2) -> None:
    """Write *data* as JSON atomically.

    The payload is serialised to a temporary file in the same directory, flushed
    to disk and only then moved over the destination with :func:`os.replace`.
    A crash therefore leaves either the old or the new complete file, never a
    truncated one.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=indent, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - best effort cleanup
                pass


def read_json(path: str | Path, default: Any = None) -> Any:
    """Read JSON from *path*, returning a copy of *default* when unavailable.

    Missing files, unreadable files and malformed JSON never raise.  A corrupt
    file is renamed to ``<name>.corrupt`` so the original bytes are preserved
    for inspection and subsequent saves can proceed cleanly.
    """
    source = Path(path)
    if not source.exists():
        return copy.deepcopy(default)
    try:
        with open(source, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        logger.warning("Could not read JSON file %s: %s", source, exc)
        backup = source.with_name(source.name + ".corrupt")
        try:
            os.replace(source, backup)
        except OSError:
            pass
        return copy.deepcopy(default)


# --------------------------------------------------------------------------- #
# Settings persistence
# --------------------------------------------------------------------------- #
def save_settings(path: str | Path, settings: Settings) -> None:
    """Validate and atomically persist *settings* to ``settings.json``."""
    settings.validate()
    payload = {"schema_version": 1, **settings.to_dict()}
    atomic_write_json(path, payload)


def load_settings(path: str | Path) -> Tuple[Settings, List[str]]:
    """Load settings from *path*.

    Returns ``(settings, warnings)``.  Missing files silently yield defaults;
    invalid or corrupt content falls back to defaults and reports a warning.
    """
    source = Path(path)
    if not source.exists():
        return Settings(), []
    raw = read_json(source, default=None)
    if raw is None:
        return Settings(), ["settings.json was unreadable or corrupt; defaults restored"]
    if not isinstance(raw, dict):
        return Settings(), ["settings.json has an invalid structure; defaults restored"]
    try:
        settings = Settings.from_dict(raw)
        settings.validate()
    except ConfigError as exc:
        return Settings(), [f"settings.json rejected ({exc}); defaults restored"]
    return settings, []
