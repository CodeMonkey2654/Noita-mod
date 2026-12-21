# Copyright 2026 the Noita RL contributors.
"""30 second replay RMS."""

from __future__ import annotations

import numpy as np
import pytest
from tests.unit.noita_rl.evaluation.cases import check

from noita_rl.evaluation.replay_checker import ReplayChecker

_ORIGIN = (0.0, 0.0)
_OVER = 0.1


class TestReplayChecker:
    """RMS over the baked 30 s window, limit 8 px."""

    def test_exact_limit_passes(self) -> None:
        """An 8 px shift on every sample is the passing boundary."""
        checker = ReplayChecker()
        human = [_ORIGIN] * checker.samples
        shifted = [(checker.limit_px, 0.0)] * checker.samples
        check("expected", condition=(checker.rms(human, shifted) == checker.limit_px))
        check("expected", condition=(checker.accept(human, shifted)))

    def test_over_limit_fails(self) -> None:
        """Anything past 8 px fails."""
        checker = ReplayChecker()
        human = [_ORIGIN] * checker.samples
        shifted = [(checker.limit_px + _OVER, 0.0)] * checker.samples
        check("expected", condition=(not checker.accept(human, shifted)))

    def test_unequal_lengths_are_rejected(self) -> None:
        """A dropped frame is not a comparable replay."""
        checker = ReplayChecker()
        human = [_ORIGIN] * checker.samples
        replay = [_ORIGIN] * (checker.samples + 1)
        with pytest.raises(ValueError, match="equal length"):
            checker.rms(human, replay)

    def test_numpy_and_list_points_are_coordinates(self) -> None:
        """Positions from numpy scalars, lists, and length-2 arrays are pixels."""
        checker = ReplayChecker()
        human = [(np.float64(0), np.int64(0))] * checker.samples
        replay = [[np.float64(checker.limit_px), 0]] * checker.samples
        check("expected", condition=(checker.accept(human, replay)))
        arrays = [np.array([0.0, 0.0])] * checker.samples
        shifted = [np.array([checker.limit_px, 0.0])] * checker.samples
        check("expected", condition=(checker.accept(arrays, shifted)))

    def test_bool_coordinate_is_rejected(self) -> None:
        """A boolean is not a pixel coordinate."""
        checker = ReplayChecker()
        human = [_ORIGIN] * checker.samples
        replay = [(True, 0.0)] * checker.samples
        with pytest.raises(TypeError, match="real numbers"):
            checker.rms(human, replay)

    def test_short_trace_is_rejected(self) -> None:
        """A trace under 30 s is not the replay contract."""
        checker = ReplayChecker()
        short = [_ORIGIN] * (checker.samples - 1)
        with pytest.raises(ValueError, match="window"):
            checker.rms(short, short)
