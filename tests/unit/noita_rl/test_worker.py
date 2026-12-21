# Copyright 2026 the Noita RL contributors.
"""Worker wires Track C's two constructors and can record without them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mlflow

from noita_rl.settings import (
    AgentSettings,
    EnvironmentSettings,
    EvaluationSettings,
    RunSettings,
    Settings,
    TrackerSettings,
)
from noita_rl.worker import Worker

if TYPE_CHECKING:
    from pathlib import Path


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        run=RunSettings(total_steps=1, seed=0),
        environment=EnvironmentSettings(kind="toy", n_envs=1, max_steps=3),
        evaluation=EvaluationSettings(suite="held_out", episodes=1, video=False, seed=0),
        tracker=TrackerSettings(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment="unit",
        ),
    )


def test_train_one_step_uses_the_real_agent(tmp_path: Path) -> None:
    """Train builds ActorCritic and PPOAgent and completes one toy step."""
    settings = Settings(
        _env_file=None,
        run=RunSettings(total_steps=1, seed=0),
        environment=EnvironmentSettings(kind="toy", n_envs=1, max_steps=8),
        agent=AgentSettings(
            rollout_steps=1,
            sequence_length=1,
            ppo_epochs=1,
            device="cpu",
            auxiliary=False,
        ),
        tracker=TrackerSettings(
            tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
            experiment="train",
        ),
    )
    Worker(settings).run("train")


def test_record_writes_a_metric(tmp_path: Path) -> None:
    """Record finishes a short toy episode and logs the step count."""
    settings = _settings(tmp_path)
    Worker(settings).run("record")
    client = mlflow.MlflowClient(settings.tracker.tracking_uri)
    experiment = client.get_experiment_by_name("unit")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert runs[0].data.metrics["record/steps"] >= 1
