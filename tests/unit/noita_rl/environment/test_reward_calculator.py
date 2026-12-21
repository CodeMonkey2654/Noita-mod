# Copyright 2026 the Noita RL contributors.
"""HP loss must cost more than reckless depth, and new rooms grant none."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from noita_rl.environment.observation_encoder import P_HP
from noita_rl.environment.packet import Packet
from noita_rl.environment.reward_calculator import RewardCalculator
from noita_rl.settings import CurriculumSettings

_BAND = 64
_FULL_BAR_CENTI = 10_000.0


def _alive(*, frame: int, depth: int) -> Packet:
    base = Packet.zeros()
    player = np.array(base.player, copy=True)
    player[P_HP] = np.float32(1.0)
    return replace(base, player=player, frame=frame, max_depth_px=depth)


def test_suicidal_dive_scores_worse_than_survival() -> None:
    """Losing a full HP bar costs more than the depth it buys."""
    reward = RewardCalculator(CurriculumSettings())
    start = _alive(frame=10, depth=0)
    dive_player = np.array(start.player, copy=True)
    dive_player[P_HP] = np.float32(0.0)
    dive = replace(
        start,
        frame=20,
        max_depth_px=_BAND * 8,
        damage_taken=_FULL_BAR_CENTI,
        died=True,
        player=dive_player,
    )
    survive = replace(start, frame=20, max_depth_px=_BAND * 2, kills=1)
    assert reward.compute(start, dive) < reward.compute(start, survive)


def test_room_transition_grants_no_free_depth() -> None:
    """Spawning deeper after the frame counter resets is not progress."""
    settings = CurriculumSettings()
    reward = RewardCalculator(settings)
    previous = _alive(frame=80, depth=_BAND)
    spawned = replace(previous, frame=1, max_depth_px=_BAND * 6)
    assert reward.compute(previous, spawned) == -settings.step_cost
