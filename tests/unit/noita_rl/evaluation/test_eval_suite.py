# Copyright 2026 the Noita RL contributors.
"""Held-out suite identity."""

from __future__ import annotations

import pytest
from tests.unit.noita_rl.evaluation.cases import check

from noita_rl.evaluation.eval_suite import EvalSuite
from noita_rl.evaluation.held_scenario import HeldScenario


def _pair(seed: int) -> tuple[HeldScenario, int]:
    return (HeldScenario(name="pit", family="hazards", blueprint="pit.json"), seed)


class TestEvalSuite:
    """Frozen pairs and a content version."""

    def test_version_tracks_the_pairs(self) -> None:
        """The same pairs version together, and a new seed does not."""
        first = EvalSuite("held_out", [_pair(1)])
        second = EvalSuite("held_out", [_pair(1)])
        changed = EvalSuite("held_out", [_pair(2)])
        check("expected", condition=(first.version == second.version))
        check("expected", condition=(first.version != changed.version))
        check("expected", condition=(first.pairs[0][1] == 1))

    def test_empty_suite_is_rejected(self) -> None:
        """A suite with no pairs is not a held-out evaluation."""
        with pytest.raises(ValueError, match="at least one"):
            EvalSuite("held_out", [])

    def test_duplicate_pair_is_rejected(self) -> None:
        """A held-out pair cannot appear twice."""
        with pytest.raises(ValueError, match="duplicate"):
            EvalSuite("held_out", [_pair(1), _pair(1)])
