# Copyright 2026 the Noita RL contributors.
"""Semantic inputs for the 64-float player vector."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True, kw_only=True)
class PlayerState:
    """Ego quantities. Positions stay relative; there is no world x or y."""

    vx: float = 0.0
    vy: float = 0.0
    on_ground: bool = True
    in_liquid: bool = False
    aim_ux: float = 1.0
    aim_uy: float = 0.0
    aim_radius: float = 32.0
    polymorphed: bool = False
    hp: float = 4.0
    max_hp: float = 4.0
    fly: float = 1.0
    fly_max: float = 1.0
    air: float = 1.0
    air_max: float = 1.0
    gold: float = 0.0
    frames_since_damage: float = 300.0
    depth_px: float = 0.0
    active_slot: int = 0
    slot_is_wand: bool = True
    stains: npt.NDArray[np.float32] = field(default_factory=lambda: np.zeros(16, dtype=np.float32))
    immunities: npt.NDArray[np.float32] = field(
        default_factory=lambda: np.zeros(16, dtype=np.float32),
    )
    has_goal: bool = False
    goal_ux: float = 0.0
    goal_uy: float = 0.0
    goal_dist: float = 0.0
    in_goal: bool = False
    time_remaining: float = 1.0
    hm_collapsed: bool = False
    steve_spawned: bool = False
