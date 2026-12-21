# Copyright 2026 the Noita RL contributors.
"""Held-out scenario labels."""

from __future__ import annotations

import pytest

from noita_rl.evaluation.held_scenario import HeldScenario


class TestHeldScenario:
    """A named room family."""

    def test_blank_name_is_rejected(self) -> None:
        """A scenario needs a name and a family."""
        with pytest.raises(ValueError, match="non-empty"):
            HeldScenario(name="", family="hazards")
