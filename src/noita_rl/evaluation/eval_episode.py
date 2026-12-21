# Copyright 2026 the Noita RL contributors.
"""One scored evaluation episode."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

_ZERO = 0.0
_ONE = 1.0
_TOLERANCE = 1e-9
_WANDS = 4
OutcomeName = Literal["death", "clear", "timeout", "desync"]
_OUTCOMES = frozenset({"death", "clear", "timeout", "desync"})


@dataclass(frozen=True, slots=True, kw_only=True)
class EvalEpisode:
    """Episode summary plus the suite identity and BAL_min parts."""

    episode_return: float
    length: int
    depth: float
    kills: int
    desyncs: int
    hp_frac: float
    gold: int
    wand_tier: int
    lava_fire_death: bool
    hm1_reached: bool
    outcome: OutcomeName
    scenario_name: str
    family: str
    seed: int
    workshop: bool
    bal_min: float
    normalized_depth: float
    normalized_power: float

    def __post_init__(self) -> None:
        """Reject a scored episode whose BAL_min does not match its parts."""
        _identity(self)
        _scores(self)


def _identity(episode: EvalEpisode) -> None:
    if episode.outcome not in _OUTCOMES:
        message = "outcome must be death, clear, timeout, or desync"
        raise ValueError(message)
    if episode.scenario_name == "" or episode.family == "":
        message = "scenario name and family must be non-empty"
        raise ValueError(message)
    if isinstance(episode.seed, bool) or not isinstance(episode.seed, int) or episode.seed < 0:
        message = "seed must be a non-negative int"
        raise ValueError(message)
    if not isinstance(episode.workshop, bool):
        message = "workshop must be a bool"
        raise TypeError(message)
    if isinstance(episode.wand_tier, bool) or not isinstance(episode.wand_tier, int):
        message = "wand_tier must be an int"
        raise TypeError(message)
    if episode.wand_tier < 0 or episode.wand_tier > _WANDS:
        message = "wand_tier must be from 0 to 4"
        raise ValueError(message)
    if not isinstance(episode.lava_fire_death, bool) or not isinstance(episode.hm1_reached, bool):
        message = "lava_fire_death and hm1_reached must be bools"
        raise TypeError(message)


def _scores(episode: EvalEpisode) -> None:
    for label, value in (
        ("bal_min", episode.bal_min),
        ("normalized_depth", episode.normalized_depth),
        ("normalized_power", episode.normalized_power),
    ):
        if not math.isfinite(value) or value < _ZERO or value > _ONE:
            message = f"{label} must be between 0 and 1"
            raise ValueError(message)
    expected = min(episode.normalized_depth, episode.normalized_power)
    if not math.isclose(episode.bal_min, expected, rel_tol=_ZERO, abs_tol=_TOLERANCE):
        message = "bal_min must be min(normalized_depth, normalized_power)"
        raise ValueError(message)
