# Copyright 2026 the Noita RL contributors.
"""Tracker writes a complete MLflow run to a temporary store."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlflow

from noita_rl.settings import Settings, TrackerSettings
from noita_rl.tracker import Tracker

if TYPE_CHECKING:
    from pathlib import Path


def test_tracker_logs_settings_and_a_metric(tmp_path: Path) -> None:
    """A run stores settings.json and the metric passed to on_metrics."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    tracker_settings = TrackerSettings(tracking_uri=uri, experiment="unit")
    settings = Settings(_env_file=None, tracker=tracker_settings)
    with Tracker(settings) as tracker:
        tracker.on_metrics({"train/steps": 1.0}, 1)
        run_id = tracker.run_id
    client = mlflow.MlflowClient(tracking_uri=uri)
    metric = client.get_metric_history(run_id, "train/steps")
    assert metric[0].value == 1.0
    names = {item.path for item in client.list_artifacts(run_id)}
    assert "settings.json" in names
