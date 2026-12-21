# Copyright 2026 the Noita RL contributors.
"""Graduation rates. Absent rates mean the suite had no evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from noita_rl.evaluation.statistics import Statistics


def _proportion(stat: Statistics | None, label: str) -> None:
    if stat is not None and stat.kind != "proportion":
        message = f"{label} must be a proportion"
        raise ValueError(message)


@dataclass(frozen=True, slots=True, kw_only=True)
class RateCard:
    """Held-out rates the stage gates read. ``None`` is missing evidence."""

    reach_rate: Statistics | None = None
    lava_fire_death_rate: Statistics | None = None
    digging_clear_rate: Statistics | None = None
    combat_win_rate: Statistics | None = None
    hm1_reach_rate: Statistics | None = None
    mines_hm1_reach_rate: Statistics | None = None
    workshop_completion_rate: Statistics | None = None

    def __post_init__(self) -> None:
        """Reject a rate that was not computed as a proportion."""
        _proportion(self.reach_rate, "reach_rate")
        _proportion(self.lava_fire_death_rate, "lava_fire_death_rate")
        _proportion(self.digging_clear_rate, "digging_clear_rate")
        _proportion(self.combat_win_rate, "combat_win_rate")
        _proportion(self.hm1_reach_rate, "hm1_reach_rate")
        _proportion(self.mines_hm1_reach_rate, "mines_hm1_reach_rate")
        _proportion(self.workshop_completion_rate, "workshop_completion_rate")
