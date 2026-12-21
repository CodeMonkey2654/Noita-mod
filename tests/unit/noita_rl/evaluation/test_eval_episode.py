# Copyright 2026 the Noita RL contributors.
"""Scored episodes."""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.unit.noita_rl.evaluation.cases import check, scored


class TestEvalEpisode:
    """BAL_min has to match its parts."""

    def test_score_keeps_the_min(self) -> None:
        """The stored BAL_min is the minimum of the two normalized parts."""
        episode = scored("locomotion", "clear", 0)
        check(
            "expected",
            condition=(episode.bal_min == min(episode.normalized_depth, episode.normalized_power)),
        )

    def test_unknown_outcome_is_rejected(self) -> None:
        """An empty outcome is not a finished episode."""
        episode = scored("locomotion", "clear", 0)
        with pytest.raises(ValueError, match="outcome"):
            replace(episode, outcome="quit")
