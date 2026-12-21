# Copyright 2026 the Noita RL contributors.
"""Read-only run lookup used by the dashboard."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from noita_rl.evaluation.run_summary import RunSummary


class RunReader(Protocol):
    """Supply runs without opening an MLflow store inside evaluation."""

    def search(self, experiment: str) -> tuple[RunSummary, ...]:
        """Return the runs recorded for ``experiment``."""
        ...
