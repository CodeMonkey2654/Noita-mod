# Copyright 2026 the Noita RL contributors.
"""Human-replay trajectory error."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

_SECONDS = 30.0
_HERTZ = 60.0
_LIMIT_PX = 8.0
_AXES = 2


def _pair(value: object) -> tuple[object, object]:
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or int(value.shape[0]) != _AXES:
            message = "a trajectory point must be an (x, y) pair"
            raise TypeError(message)
        left: object = value[0]
        right: object = value[1]
        return left, right
    if isinstance(value, (tuple, list)) and len(value) == _AXES:
        return value[0], value[1]
    message = "a trajectory point must be an (x, y) pair"
    raise TypeError(message)


def _coord(value: object) -> float:
    # bool is an int, and np.int64 is not an int. Both show up in traced positions.
    if isinstance(value, (bool, np.bool_)):
        message = "trajectory coordinates must be real numbers"
        raise TypeError(message)
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
    else:
        message = "trajectory coordinates must be real numbers"
        raise TypeError(message)
    if not math.isfinite(number):
        message = "trajectory coordinates must be finite"
        raise ValueError(message)
    return number


def _point(value: object) -> tuple[float, float]:
    x_coord, y_coord = _pair(value)
    return _coord(x_coord), _coord(y_coord)


class ReplayChecker:
    """RMS pixel error of a 30 s replay against the human trace."""

    def __init__(self) -> None:
        """Use the 30 s, 60 Hz, 8 px replay contract."""
        self.seconds = _SECONDS
        self.sample_hz = _HERTZ
        self.limit_px = _LIMIT_PX

    @property
    def samples(self) -> int:
        """Number of samples in the comparison window."""
        return round(self.seconds * self.sample_hz)

    def rms(self, human: Sequence[object], replay: Sequence[object]) -> float:
        """Return the root-mean-square Euclidean error over the first 30 s."""
        if len(human) != len(replay):
            message = "trajectories must have equal length"
            raise ValueError(message)
        window = self.samples
        if len(human) < window:
            message = "trajectory is shorter than the required window"
            raise ValueError(message)
        total = 0.0
        for index in range(window):
            human_x, human_y = _point(human[index])
            replay_x, replay_y = _point(replay[index])
            dx = human_x - replay_x
            dy = human_y - replay_y
            total += dx * dx + dy * dy
        return math.sqrt(total / window)

    def accept(self, human: Sequence[object], replay: Sequence[object]) -> bool:
        """Return whether the RMS error is within the pixel limit."""
        return self.rms(human, replay) <= self.limit_px
