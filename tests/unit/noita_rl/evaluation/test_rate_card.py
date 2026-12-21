# Copyright 2026 the Noita RL contributors.
"""Graduation rate card."""

from __future__ import annotations

import pytest

from noita_rl.evaluation.rate_card import RateCard
from noita_rl.evaluation.statistics import Statistics


class TestRateCard:
    """Rates are proportions."""

    def test_continuous_rate_is_rejected(self) -> None:
        """A Student-t sample is not a graduation rate."""
        with pytest.raises(ValueError, match="proportion"):
            RateCard(reach_rate=Statistics((0.2, 0.4)))
