# Copyright 2026 the Noita RL contributors.
"""Statistics intervals."""

from __future__ import annotations

import math

import pytest
from tests.unit.noita_rl.evaluation.cases import check

from noita_rl.evaluation.statistics import Statistics

_SAMPLE = (1.0, 2.0, 3.0)
_MEAN = 2.0
_STD = 1.0
_LOWER = -0.48413771175032627
_UPPER = 4.484137711750327
_TRIALS = 100
_WILSON_UPPER = 0.03699349820698568


class TestStatistics:
    """Continuous and Wilson summaries."""

    def test_student_t_interval(self) -> None:
        """Three values use the df=2 Student-t 95% interval."""
        summary = Statistics(_SAMPLE)
        check("expected", condition=(summary.mean == _MEAN))
        check("expected", condition=(summary.std == _STD))
        check("expected", condition=(math.isclose(summary.interval.lower, _LOWER)))
        check("expected", condition=(math.isclose(summary.interval.upper, _UPPER)))
        check("expected", condition=(summary.kind == "continuous"))

    def test_zero_variance_collapses(self) -> None:
        """Identical values have no interval width."""
        summary = Statistics((5.0, 5.0, 5.0))
        check("expected", condition=(summary.std == 0.0))
        same = summary.interval.lower == summary.interval.upper == summary.mean
        check("expected", condition=same)

    def test_wilson_all_successes_touches_one(self) -> None:
        """A perfect sample has upper bound 1 and a lower bound below 1."""
        summary = Statistics.proportion(_TRIALS, _TRIALS)
        check("expected", condition=(summary.interval.upper == 1.0))
        check("expected", condition=(summary.interval.lower < 1.0))

    def test_single_value_is_degenerate(self) -> None:
        """One observation has no sample spread."""
        summary = Statistics((4.0,))
        check(
            "expected",
            condition=(summary.interval.lower == summary.interval.upper == summary.mean),
        )

    def test_empty_sample_is_rejected(self) -> None:
        """An empty sample is not a summary."""
        with pytest.raises(ValueError, match="at least one"):
            Statistics(())

    def test_non_finite_is_rejected(self) -> None:
        """NaN is not a measurement."""
        with pytest.raises(ValueError, match="finite"):
            Statistics((1.0, math.nan))

    def test_wilson_zero_events(self) -> None:
        """Zero events in 100 trials sit under a 5% upper bound."""
        summary = Statistics.proportion(0, _TRIALS)
        check("expected", condition=(summary.interval.lower == 0.0))
        check("expected", condition=(math.isclose(summary.interval.upper, _WILSON_UPPER)))
        check("expected", condition=(summary.kind == "proportion"))

    def test_proportion_rejects_bad_counts(self) -> None:
        """Successes outside the trial count are rejected."""
        with pytest.raises(ValueError, match="successes"):
            Statistics.proportion(_TRIALS + 1, _TRIALS)
