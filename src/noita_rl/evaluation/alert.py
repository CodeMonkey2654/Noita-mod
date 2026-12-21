# Copyright 2026 the Noita RL contributors.
"""One training or evaluation alert."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class Alert:
    """A threshold crossing. Fatal alerts fail the run."""

    metric: str
    value: float
    threshold: float
    fatal: bool
    message: str

    def __post_init__(self) -> None:
        """Reject an alert that does not name a finite observation."""
        if self.metric == "" or self.message == "":
            message = "alert metric and message must be non-empty"
            raise ValueError(message)
        if not math.isfinite(self.value) or not math.isfinite(self.threshold):
            message = "alert value and threshold must be finite"
            raise ValueError(message)
