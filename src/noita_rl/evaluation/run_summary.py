# Copyright 2026 the Noita RL contributors.
"""One comparable training run."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


def _metric(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        message = "run metric must be a real number"
        raise TypeError(message)
    number = float(value)
    if not math.isfinite(number):
        message = "run metric must be finite"
        raise ValueError(message)
    return number


@dataclass(frozen=True, slots=True, kw_only=True)
class RunSummary:
    """Identity and numeric metrics for one MLflow run."""

    run_id: str
    name: str
    metrics: Mapping[str, float]

    def __post_init__(self) -> None:
        """Copy metrics so a later mutation cannot change the comparison."""
        if self.run_id == "" or self.name == "":
            message = "run id and name must be non-empty"
            raise ValueError(message)
        copied = {str(key): _metric(value) for key, value in self.metrics.items()}
        object.__setattr__(self, "metrics", MappingProxyType(copied))
