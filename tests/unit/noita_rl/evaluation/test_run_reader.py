# Copyright 2026 the Noita RL contributors.
"""Run reader port."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tests.unit.noita_rl.evaluation.cases import check

from noita_rl.evaluation.run_summary import RunSummary

if TYPE_CHECKING:
    from noita_rl.evaluation.run_reader import RunReader


class _Fixed:
    def search(self, experiment: str) -> tuple[RunSummary, ...]:
        return (RunSummary(run_id=experiment, name=experiment, metrics={}),)


class TestRunReader:
    """Dashboard reads runs through this port."""

    def test_search_returns_runs(self) -> None:
        """A reader can be called without MLflow."""
        reader: RunReader = _Fixed()
        found = reader.search("held")
        check("expected", condition=(found[0].run_id == "held"))
