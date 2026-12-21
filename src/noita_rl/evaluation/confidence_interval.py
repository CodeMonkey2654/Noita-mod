# Copyright 2026 the Noita RL contributors.
"""A closed 95% confidence interval."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class ConfidenceInterval:
    """Lower and upper bounds of the canonical 95% interval."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        """Reject a bound that is not finite or not ordered."""
        if not math.isfinite(self.lower) or not math.isfinite(self.upper):
            message = "confidence bounds must be finite"
            raise ValueError(message)
        if self.lower > self.upper:
            message = "confidence lower bound must not exceed the upper bound"
            raise ValueError(message)
