# Copyright 2026 the Noita RL contributors.
"""Alert records."""

from __future__ import annotations

import pytest

from noita_rl.evaluation.alert import Alert


class TestAlert:
    """A threshold crossing."""

    def test_requires_a_name_and_finite_numbers(self) -> None:
        """Blank or non-finite alerts are rejected."""
        with pytest.raises(ValueError, match="non-empty"):
            Alert(metric="", value=1.0, threshold=0.0, fatal=True, message="desync")
        with pytest.raises(ValueError, match="finite"):
            Alert(
                metric="env/desync_per_1k",
                value=float("nan"),
                threshold=0.0,
                fatal=True,
                message="desync",
            )
