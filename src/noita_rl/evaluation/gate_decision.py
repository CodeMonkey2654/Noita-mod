# Copyright 2026 the Noita RL contributors.
"""Whether one curriculum stage may graduate."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class GateDecision:
    """Pass only when every required check held."""

    stage: int
    passed: bool
    failures: tuple[str, ...]

    def __post_init__(self) -> None:
        """Reject a decision that contradicts its failure list."""
        if self.stage < 0:
            message = "stage must be non-negative"
            raise ValueError(message)
        if self.passed == (len(self.failures) > 0):
            message = "passed must be true only when failures is empty"
            raise ValueError(message)
        if len(set(self.failures)) != len(self.failures):
            message = "failures must be unique"
            raise ValueError(message)
