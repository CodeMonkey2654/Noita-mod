# Copyright 2026 the Noita RL contributors.
"""The MLflow run boundary."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Self

import mlflow

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


if TYPE_CHECKING:
    from types import TracebackType

    from noita_rl.settings import Settings


class Tracker:
    """Log parameters, metrics, and artifacts for one run."""

    def __init__(self, settings: Settings) -> None:
        """Remember the settings that will be logged."""
        self.settings = settings
        self.run_id = ""
        self._active = False

    def __enter__(self) -> Self:
        """Open the run and store settings.json."""
        mlflow.set_tracking_uri(self.settings.tracker.tracking_uri)
        mlflow.set_experiment(self.settings.tracker.experiment)
        run = mlflow.start_run(run_name=self.settings.run.name)
        self._active = True
        self.run_id = str(run.info.run_id)
        mlflow.log_params(_params(self.settings))
        self._log_settings()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the run. A raised body marks it failed."""
        del exc, tb
        if not self._active:
            return
        mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
        self._active = False

    def on_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Log numeric metrics at one step."""
        mlflow.log_metrics(metrics, step=step)

    def on_checkpoint(self, path: Path, step: int) -> None:
        """Store a checkpoint file on the active run."""
        del step
        self.log_artifact(path, "checkpoints")

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        """Upload one file into the active run."""
        mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def _log_settings(self) -> None:
        """Log settings."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(self.settings.model_dump_json(indent=2), encoding="utf-8")
            self.log_artifact(path)


def _params(settings: Settings) -> dict[str, str]:
    """Params."""
    flat = _walk(json.loads(settings.model_dump_json()), "")
    flat["git_commit"] = _git_commit()
    return {key: value[:500] for key, value in flat.items()}


def _walk(value: object, prefix: str) -> dict[str, str]:
    """Walk."""
    if isinstance(value, dict):
        flat: dict[str, str] = {}
        for key, item in value.items():
            if isinstance(key, str):
                flat.update(_walk(item, f"{prefix}{key}__"))
        return flat
    label = prefix.removesuffix("__")
    if isinstance(value, list):
        return {label: ",".join(str(item) for item in value)}
    return {label: str(value)}


def _git_commit() -> str:
    """Git commit."""
    try:
        git = shutil.which("git")
        if git is None:
            return "unknown"
        completed = subprocess.run(  # noqa: S603
            [git, "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"
    if completed.returncode != 0:
        return "unknown"
    return completed.stdout.strip() or "unknown"
