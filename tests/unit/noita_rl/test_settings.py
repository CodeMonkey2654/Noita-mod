# Copyright 2026 the Noita RL contributors.
"""Settings reject unknown keys and nest environment variables."""

from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

from noita_rl.settings import Settings


def test_unknown_nested_key_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo in AGENT__* fails before a run starts."""
    monkeypatch.setenv("AGENT__LERNING_RATE", "0.1")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_nested_environment_variable_overrides_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """ENVIRONMENT__N_ENVS sets the nested field."""
    monkeypatch.setenv("ENVIRONMENT__N_ENVS", "3")
    settings = Settings(_env_file=None)
    assert settings.environment.n_envs == int(os.environ["ENVIRONMENT__N_ENVS"])
    assert settings.environment.kind == "toy"
