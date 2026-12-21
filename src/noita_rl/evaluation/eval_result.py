# Copyright 2026 the Noita RL contributors.
"""Structured result of one held-out evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from noita_rl.evaluation.breakdown import Breakdown
    from noita_rl.evaluation.eval_episode import EvalEpisode
    from noita_rl.evaluation.rate_card import RateCard
    from noita_rl.evaluation.statistics import Statistics

_ZERO = 0.0
_ONE = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class EvalResult:
    """Suite identity, per-episode scores, intervals, and breakdowns."""

    suite_name: str
    suite_version: str
    episodes: tuple[EvalEpisode, ...]
    bal_min: Statistics
    normalized_depth: Statistics
    normalized_power: Statistics
    episode_return: Statistics
    depth: Statistics
    desync_per_1k: float
    rates: RateCard
    sense_ms_p99: float | None = None
    replay_rms_px: float | None = None
    scripted_hm1_rate: float | None = None
    by_scenario: tuple[Breakdown, ...] = ()
    by_stage: tuple[Breakdown, ...] = ()

    def __post_init__(self) -> None:
        """Reject a result that does not describe a finished suite."""
        if self.suite_name == "" or self.suite_version == "":
            message = "suite name and version must be non-empty"
            raise ValueError(message)
        if not self.episodes:
            message = "evaluation requires at least one episode"
            raise ValueError(message)
        count = len(self.episodes)
        for label, stat in (
            ("bal_min", self.bal_min),
            ("normalized_depth", self.normalized_depth),
            ("normalized_power", self.normalized_power),
            ("episode_return", self.episode_return),
            ("depth", self.depth),
        ):
            if stat.n != count or stat.kind != "continuous":
                message = f"{label} must summarize every episode as a continuous metric"
                raise ValueError(message)
        if not math.isfinite(self.desync_per_1k) or self.desync_per_1k < _ZERO:
            message = "desync_per_1k must be a finite non-negative number"
            raise ValueError(message)
        _optional(self.sense_ms_p99, "sense_ms_p99")
        _optional(self.replay_rms_px, "replay_rms_px")
        _rate(self.scripted_hm1_rate)

    def with_stage0(self, sense_ms_p99: float, replay_rms_px: float) -> EvalResult:
        """Attach the Stage 0 sense and replay measurements."""
        return replace(self, sense_ms_p99=sense_ms_p99, replay_rms_px=replay_rms_px)

    def with_baseline(self, scripted_hm1_rate: float) -> EvalResult:
        """Attach the scripted HM1 rate Stage 4 has to beat."""
        return replace(self, scripted_hm1_rate=scripted_hm1_rate)


def _rate(value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        message = "scripted_hm1_rate must be a real number"
        raise TypeError(message)
    if not math.isfinite(float(value)) or float(value) < _ZERO or float(value) > _ONE:
        message = "scripted_hm1_rate must be between 0 and 1"
        raise ValueError(message)


def _optional(value: float | None, label: str) -> None:
    if value is not None and (not math.isfinite(value) or value < _ZERO):
        message = f"{label} must be a finite non-negative number"
        raise ValueError(message)
