# Copyright 2026 the Noita RL contributors.
"""Run summaries."""

from __future__ import annotations

import pytest
from tests.unit.noita_rl.evaluation.cases import check

from noita_rl.evaluation.run_summary import RunSummary

_VALUE = 0.5


class TestRunSummary:
    """Copied finite metrics."""

    def test_caller_cannot_mutate_metrics(self) -> None:
        """The summary keeps its own copy."""
        payload = {"eval/bal_min": _VALUE}
        summary = RunSummary(run_id="run", name="demo", metrics=payload)
        payload["eval/bal_min"] = 0.0
        check("expected", condition=(summary.metrics["eval/bal_min"] == _VALUE))

    def test_blank_id_is_rejected(self) -> None:
        """A run needs an id and a name."""
        with pytest.raises(ValueError, match="non-empty"):
            RunSummary(run_id="", name="demo", metrics={})
