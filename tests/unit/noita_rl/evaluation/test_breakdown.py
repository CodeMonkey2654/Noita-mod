# Copyright 2026 the Noita RL contributors.
"""Scenario breakdowns."""

from __future__ import annotations

import pytest

from noita_rl.evaluation.breakdown import Breakdown
from noita_rl.evaluation.statistics import Statistics


class TestBreakdown:
    """Group size must match the statistics."""

    def test_count_must_match(self) -> None:
        """A breakdown cannot claim a different episode count."""
        rate = Statistics.proportion(1, 1)
        bal = Statistics((0.5,))
        with pytest.raises(ValueError, match="episode count"):
            Breakdown(key="pit", episodes=2, clear_rate=rate, bal_min=bal)
