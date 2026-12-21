# Copyright 2026 the Noita RL contributors.
"""The command line accepts only train, evaluate, or record."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from noita_rl.cli import main

if TYPE_CHECKING:
    from pathlib import Path


def test_unknown_command_is_rejected() -> None:
    """Extra words and unknown commands exit before a run starts."""
    with pytest.raises(SystemExit, match="usage"):
        main(["train", "--help"])
    with pytest.raises(SystemExit, match="usage"):
        main(["install-mod"])


def test_record_uses_nested_environment_variables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Record reads Settings from the environment and finishes a toy episode."""
    monkeypatch.setenv("ENVIRONMENT__KIND", "toy")
    monkeypatch.setenv("ENVIRONMENT__MAX_STEPS", "2")
    monkeypatch.setenv("TRACKER__TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("TRACKER__EXPERIMENT", "cli")
    main(["record"])
