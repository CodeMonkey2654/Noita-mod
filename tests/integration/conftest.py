# Copyright 2026 the Noita RL contributors.
"""Keep integration tests off the developer environment."""

from __future__ import annotations

import os

import pytest

_PREFIXES = (
    "RUN__",
    "ENVIRONMENT__",
    "AGENT__",
    "CURRICULUM__",
    "EVALUATION__",
    "TRACKER__",
)


@pytest.fixture(autouse=True)
def _clear_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop nested settings variables so tests see code defaults."""
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    for key in list(os.environ):
        if key.startswith(_PREFIXES):
            monkeypatch.delenv(key, raising=False)
