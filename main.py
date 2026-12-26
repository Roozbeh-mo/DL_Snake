"""DL Snake — Deep Q-Network Snake laboratory.

Run ``python main.py`` to open the desktop application.
"""

from __future__ import annotations

import argparse
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DL Snake · Deep Q-Network Lab")
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Directory that contains data/ and models/ (defaults to the project folder).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducible sessions.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--fullscreen",
        action="store_true",
        help="Start in fullscreen at the desktop resolution (F11 toggles at runtime).",
    )
    mode_group.add_argument(
        "--windowed",
        action="store_true",
        help="Start in a resizable window (this is already the default; kept for compatibility).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s · %(levelname)s · %(name)s · %(message)s")
    try:
        import pygame  # noqa: F401
    except ImportError:
        print(
            "Pygame is not installed. Run: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "PyTorch is not installed. Run: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print(
            "Matplotlib is not installed. Run: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    from ui.app import App

    app = App(base_dir=args.base_dir, seed=args.seed, fullscreen=bool(args.fullscreen))
    try:
        app.run()
    except KeyboardInterrupt:
        app.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
