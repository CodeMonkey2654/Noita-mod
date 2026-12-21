# Copyright 2026 the Noita RL contributors.
"""95% interval bounds."""

from __future__ import annotations

import pytest

from noita_rl.evaluation.confidence_interval import ConfidenceInterval


class TestConfidenceInterval:
    """Ordered finite bounds."""

    def test_rejects_an_inverted_interval(self) -> None:
        """The lower bound cannot exceed the upper bound."""
        with pytest.raises(ValueError, match="lower bound"):
            ConfidenceInterval(lower=1.0, upper=0.0)
