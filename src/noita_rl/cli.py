# Copyright 2026 the Noita RL contributors.
"""Command line. The only argument selects train, evaluate, or record."""

from __future__ import annotations

import sys

from noita_rl.settings import Settings
from noita_rl.worker import Worker

_COMMANDS = ("train", "evaluate", "record")


def main(argv: list[str] | None = None) -> None:
    """Run the selected command. Settings come from the environment."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] not in _COMMANDS:
        message = "usage: noita-rl {train|evaluate|record}"
        raise SystemExit(message)
    Worker(Settings()).run(args[0])
