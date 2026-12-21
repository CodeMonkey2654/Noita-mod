# Copyright 2026 the Noita RL contributors.
"""Typed settings. Environment variables use a double underscore."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_FORBID = ConfigDict(extra="forbid")
NOITA_DIR = Path("C:/Program Files (x86)/Steam/steamapps/common/Noita")


class RunSettings(BaseModel):
    """Identity and length of one run."""

    model_config = _FORBID
    name: str = "noita-rl"
    notes: str = ""
    total_steps: int = Field(default=256, ge=1)
    seed: int = 0


class EnvironmentSettings(BaseModel):
    """Simulator kind, lockstep timing, and the channel directory."""

    model_config = _FORBID
    kind: Literal["toy", "noita"] = "toy"
    n_envs: int = Field(default=1, ge=1, le=64)
    frame_skip: int = Field(default=4, ge=1)
    channel_dir: Path | None = None
    step_timeout_s: float = Field(default=30.0, gt=0)
    poll_s: float = Field(default=0.0005, gt=0)
    max_workshop_steps: int = Field(default=16, ge=1)
    max_steps: int = Field(default=300, ge=1)


class AgentSettings(BaseModel):
    """Policy hyperparameters read by ActorCritic and PPOAgent."""

    model_config = _FORBID
    kind: Literal["ppo", "random", "scripted"] = "ppo"
    learning_rate: float = 3e-4
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    aux_coef: float = 0.1
    max_grad_norm: float = 0.5
    rollout_steps: int = Field(default=128, ge=1)
    sequence_length: int = Field(default=32, ge=1)
    ppo_epochs: int = Field(default=4, ge=1)
    gamma_combat: float = 0.995
    gamma_workshop: float = 0.99
    gae_lambda: float = 0.95
    device: str = "cpu"
    aim_conditioning: bool = True
    auxiliary: bool = False
    privileged_dim: int = Field(default=64, ge=0)
    workshop_actions: int = Field(default=299, ge=1)
    checkpoint_every: int = Field(default=0, ge=0)

    @field_validator("device")
    @classmethod
    def _device(cls, value: str) -> str:
        allowed = {"auto", "cpu", "mps", "cuda"}
        if value not in allowed:
            message = "device must be auto, cpu, mps, or cuda"
            raise ValueError(message)
        return value


class CurriculumSettings(BaseModel):
    """Reward weights. The stage number is also a privileged feature."""

    model_config = _FORBID
    stage: int = Field(default=0, ge=0, le=4)
    depth_band_px: int = 64
    clear_bonus: float = 5.0
    kill_bonus: float = 1.0
    damage_dealt_coef: float = 0.1
    damage_cap: float = 1.0
    damage_taken_coef: float = 25.0
    heal_coef: float = 1.0
    death_penalty: float = 2.0
    step_cost: float = 0.001


class EvaluationSettings(BaseModel):
    """Fields the held-out evaluator reads."""

    model_config = _FORBID
    suite: str = "held_out"
    episodes: int = Field(default=2, ge=1)
    video: bool = False
    seed: int = 0


class TrackerSettings(BaseModel):
    """MLflow store for this process."""

    model_config = _FORBID
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment: str = "noita-rl"


class Settings(BaseSettings):
    """All configuration for one process."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        extra="forbid",
    )
    run: RunSettings = Field(default_factory=RunSettings)
    environment: EnvironmentSettings = Field(default_factory=EnvironmentSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    curriculum: CurriculumSettings = Field(default_factory=CurriculumSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    tracker: TrackerSettings = Field(default_factory=TrackerSettings)
    # Flat fields the live-game and headless envs still read directly.
    noita_exe: Path = NOITA_DIR / "noita.exe"
    mod_source: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "mod")
    mod_install: Path = NOITA_DIR / "mods" / "noita_rl"
    window_title: str = "Noita"
    action_repeat: int = 4
    launch_timeout_s: float = 90.0
    step_timeout_s: float = 5.0
    frame_wait_s: float = 0.05
