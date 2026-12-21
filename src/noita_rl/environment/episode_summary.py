# Copyright 2026 the Noita RL contributors.
"""Terminal episode fields shared with evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from noita_rl.environment.observation_encoder import P_GOAL, P_HP, P_STAIN

if TYPE_CHECKING:
    from noita_rl.environment.packet import Packet

_ZERO = 0.0
_ONE = 1.0
_WANDS = 4
_LAVA = 12
_FIRE = 13
_PORTAL = 20
_IN_GOAL = 4
_HM1_DEPTH_PX = 4096
_PLAYER_ROW = 20
_PLAYER_COL = 32
_PRESENT = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class EpisodeSummary:
    """Bookkeeping for one finished episode."""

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

    def __post_init__(self) -> None:
        """Reject a summary the metrics cannot score."""
        if not math.isfinite(self.episode_return):
            message = "episode_return must be finite"
            raise ValueError(message)
        if self.length < 1:
            message = "length must be at least 1"
            raise ValueError(message)
        if self.depth < _ZERO or not math.isfinite(self.depth):
            message = "depth must be finite and non-negative"
            raise ValueError(message)
        if self.kills < 0 or self.desyncs < 0 or self.gold < 0:
            message = "kills, desyncs, and gold must be non-negative"
            raise ValueError(message)
        if self.hp_frac < _ZERO or self.hp_frac > _ONE or not math.isfinite(self.hp_frac):
            message = "hp_frac must be between 0 and 1"
            raise ValueError(message)
        if isinstance(self.wand_tier, bool) or self.wand_tier < 0 or self.wand_tier > _WANDS:
            message = "wand_tier must be an int from 0 to 4"
            raise ValueError(message)
        if not isinstance(self.lava_fire_death, bool):
            message = "lava_fire_death must be a bool"
            raise TypeError(message)
        if not isinstance(self.hm1_reached, bool):
            message = "hm1_reached must be a bool"
            raise TypeError(message)

    def mapping(self) -> dict[str, object]:
        """Return the dict evaluation and the agent both read."""
        return {
            "episode_return": self.episode_return,
            "length": self.length,
            "depth": self.depth,
            "kills": self.kills,
            "desyncs": self.desyncs,
            "hp_frac": self.hp_frac,
            "gold": self.gold,
            "wand_tier": self.wand_tier,
            "lava_fire_death": self.lava_fire_death,
            "hm1_reached": self.hm1_reached,
        }

    @classmethod
    def from_packet(
        cls,
        packet: Packet,
        *,
        episode_return: float,
        length: int,
        desyncs: int,
    ) -> EpisodeSummary:
        """Read BAL_min inputs and the hazard and portal flags from one packet."""
        cell = int(packet.grid_fine[_PLAYER_ROW, _PLAYER_COL])
        on_fire = float(packet.player[P_STAIN]) > _ZERO
        in_lava_or_fire = cell in {_LAVA, _FIRE}
        died = packet.outcome == "death"
        in_goal = float(packet.player[P_GOAL + _IN_GOAL]) > _ZERO
        deep_portal = in_goal and packet.max_depth_px >= _HM1_DEPTH_PX
        present = packet.wand_stats[:, _PRESENT] > _ZERO
        return cls(
            episode_return=episode_return,
            length=length,
            depth=float(packet.max_depth_px),
            kills=packet.kills,
            desyncs=desyncs,
            hp_frac=float(packet.player[P_HP]),
            gold=packet.gold,
            wand_tier=int(np.count_nonzero(present)),
            lava_fire_death=died and (on_fire or in_lava_or_fire),
            hm1_reached=packet.cleared and (cell == _PORTAL or deep_portal),
        )
