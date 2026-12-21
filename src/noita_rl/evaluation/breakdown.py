# Copyright 2026 the Noita RL contributors.
"""Aggregates for one scenario or curriculum stage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from noita_rl.evaluation.statistics import Statistics


@dataclass(frozen=True, slots=True, kw_only=True)
class Breakdown:
    """Clear rate and BAL_min for one group of episodes."""

    key: str
    episodes: int
    clear_rate: Statistics
    bal_min: Statistics

    def __post_init__(self) -> None:
        """Reject an empty or mislabeled group."""
        if self.key == "":
            message = "breakdown key must be non-empty"
            raise ValueError(message)
        counts_match = self.episodes == self.clear_rate.n and self.episodes == self.bal_min.n
        if self.episodes < 1 or not counts_match:
            message = "breakdown episode count must match its statistics"
            raise ValueError(message)
        if self.clear_rate.kind != "proportion":
            message = "clear_rate must be a proportion"
            raise ValueError(message)
