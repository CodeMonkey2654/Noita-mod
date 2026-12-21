# Copyright 2026 the Noita RL contributors.
"""Compare runs on one metric."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from noita_rl.evaluation.run_reader import RunReader
    from noita_rl.evaluation.run_summary import RunSummary


class Dashboard:
    """Render a deterministic text table from an injected run reader."""

    def __init__(self, reader: RunReader) -> None:
        """Store the reader. No network client is opened here."""
        self.reader = reader

    def compare(self, experiment: str, metric: str) -> str:
        """Return a table sorted by ``metric`` descending, then run id."""
        if experiment == "" or metric == "":
            message = "experiment and metric must be non-empty"
            raise ValueError(message)
        ranked: list[RunSummary] = []
        missing: list[RunSummary] = []
        for run in self.reader.search(experiment):
            if metric in run.metrics:
                ranked.append(run)
            else:
                missing.append(run)
        ranked.sort(key=lambda run: (-run.metrics[metric], run.run_id))
        missing.sort(key=lambda run: run.run_id)
        lines = [
            f"experiment={experiment}",
            f"metric={metric}",
            "run_id\tname\tvalue",
        ]
        lines.extend(f"{run.run_id}\t{run.name}\t{run.metrics[metric]:.6f}" for run in ranked)
        lines.extend(f"{run.run_id}\t{run.name}\tmissing" for run in missing)
        return "\n".join(lines) + "\n"
