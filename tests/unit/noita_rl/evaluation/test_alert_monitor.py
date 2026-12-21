# Copyright 2026 the Noita RL contributors.
"""Alert thresholds."""

from __future__ import annotations

import pytest
from tests.unit.noita_rl.evaluation.cases import MemoryTracker, check

from noita_rl.evaluation.alert_monitor import (
    BAL_LOW,
    BAL_MIN,
    DEPTH_HIGH,
    DESYNC_PER_1K,
    ECHO_LIMIT,
    ECHO_MISMATCH_RATE,
    ENTROPY_LIMIT,
    ENTROPY_STEPS,
    NORMALIZED_DEPTH,
    POLICY_ENTROPY,
    SENSE_LIMIT,
    SENSE_MS_P99,
    TRAIN_STEP,
    AlertMonitor,
)

_MARGIN = 0.01


class TestAlertMonitor:
    """Fatal desync and the other spec alerts."""

    def test_desync_is_fatal(self) -> None:
        """A positive desync rate fails the run and is recorded."""
        tracker = MemoryTracker()
        alerts = AlertMonitor(tracker).check({DESYNC_PER_1K: _MARGIN, TRAIN_STEP: 1.0})
        check("expected", condition=(len(alerts) == 1))
        check("expected", condition=(alerts[0].fatal))
        check("expected", condition=(tracker.metrics[0][0][f"alert/{DESYNC_PER_1K}"] == 1.0))

    def test_zero_desync_is_quiet(self) -> None:
        """Exact zero does not alert."""
        alerts = AlertMonitor(MemoryTracker()).check({DESYNC_PER_1K: 0.0})
        check("expected", condition=(alerts == []))

    def test_sense_and_echo_boundaries(self) -> None:
        """The ceilings are strict greater-than."""
        monitor = AlertMonitor(MemoryTracker())
        check("expected", condition=(monitor.check({SENSE_MS_P99: SENSE_LIMIT}) == []))
        check(
            "expected",
            condition=(
                monitor.check({SENSE_MS_P99: SENSE_LIMIT + _MARGIN})[0].metric == SENSE_MS_P99
            ),
        )
        check("expected", condition=(monitor.check({ECHO_MISMATCH_RATE: ECHO_LIMIT}) == []))
        echo = monitor.check({ECHO_MISMATCH_RATE: ECHO_LIMIT + _MARGIN})
        check("expected", condition=(echo[0].metric == ECHO_MISMATCH_RATE))

    def test_entropy_window(self) -> None:
        """Entropy collapse alerts only inside the first 500k steps."""
        monitor = AlertMonitor(MemoryTracker())
        early = {POLICY_ENTROPY: ENTROPY_LIMIT - _MARGIN, TRAIN_STEP: float(ENTROPY_STEPS - 1)}
        check("expected", condition=(monitor.check(early)[0].metric == POLICY_ENTROPY))
        late = {POLICY_ENTROPY: ENTROPY_LIMIT - _MARGIN, TRAIN_STEP: float(ENTROPY_STEPS)}
        check("expected", condition=(monitor.check(late) == []))
        edge = {POLICY_ENTROPY: ENTROPY_LIMIT, TRAIN_STEP: 0.0}
        check("expected", condition=(monitor.check(edge) == []))

    def test_speed_dive_needs_depth_and_power(self) -> None:
        """High depth with low BAL_min is the speed-dive flag."""
        monitor = AlertMonitor(MemoryTracker())
        diving = {BAL_MIN: BAL_LOW - _MARGIN, NORMALIZED_DEPTH: DEPTH_HIGH}
        check("expected", condition=(monitor.check(diving)[0].metric == BAL_MIN))
        deep_ready = {BAL_MIN: BAL_LOW, NORMALIZED_DEPTH: DEPTH_HIGH}
        check("expected", condition=(monitor.check(deep_ready) == []))
        shallow = {BAL_MIN: BAL_LOW - _MARGIN, NORMALIZED_DEPTH: DEPTH_HIGH - _MARGIN}
        check("expected", condition=(monitor.check(shallow) == []))

    def test_negative_desync_is_rejected(self) -> None:
        """A negative rate is corrupt input."""
        with pytest.raises(ValueError, match="non-negative"):
            AlertMonitor(MemoryTracker()).check({DESYNC_PER_1K: -_MARGIN})
