# Copyright 2026 the Noita RL contributors.
"""A scenario label used when evaluation has only a name."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class HeldScenario:
    """Minimal scenario. ``family`` defaults to ``name`` for unlabeled resets."""

    name: str
    family: str
    blueprint: str = ""
    workshop: bool = False

    def __post_init__(self) -> None:
        """Reject a blank label."""
        if self.name == "" or self.family == "":
            message = "scenario name and family must be non-empty"
            raise ValueError(message)
        if not isinstance(self.workshop, bool):
            message = "workshop must be a bool"
            raise TypeError(message)
