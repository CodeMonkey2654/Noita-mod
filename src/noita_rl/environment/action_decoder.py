# Copyright 2026 the Noita RL contributors.
"""Mask combat heads and turn an action into a command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from noita_rl.environment.action import HEADS, N_WORKSHOP, NVEC, Action
from noita_rl.environment.action_mask import ActionMask
from noita_rl.environment.command import Command

_NONE = -1

if TYPE_CHECKING:
    from noita_rl.environment.packet import Packet
    from noita_rl.settings import EnvironmentSettings

_ALT = 5
_WAND = 6
_DONE = 0
_WANDS = 4
_REROLL = 4
_BUY = 5
_OFFERS = 6
_PERKS = 3
_PRICE = 7
_PICKED = 1
_COST = 2
_GOLD_SCALE = 1000.0


class ActionDecoder:
    """Apply per-room masks and emit one command line."""

    def __init__(self, settings: EnvironmentSettings) -> None:
        """Remember frame skip. The action space shape does not change."""
        self.settings = settings

    def mask(self, packet: Packet) -> ActionMask:
        """Return legal indexes. A disabled head allows only neutral 0."""
        enabled = packet.enabled_heads
        rows: dict[str, npt.NDArray[np.bool_]] = {}
        for index, (name, size) in enumerate(zip(HEADS, NVEC, strict=True)):
            allowed = np.zeros(size, dtype=np.bool_)
            if (enabled >> index) & 1:
                allowed[:] = True
                if index == _ALT:
                    allowed[:] = False
                    for bit in range(size):
                        if (packet.alt_legal >> bit) & 1:
                            allowed[bit] = True
                if index == _WAND:
                    _mask_wands(packet, allowed)
            if not bool(allowed.any()):
                allowed[0] = True
            if packet.mode == "workshop":
                allowed[:] = False
                allowed[0] = True
            rows[name] = allowed
        return ActionMask(
            move=rows["move"],
            vertical=rows["vertical"],
            aim_angle=rows["aim_angle"],
            aim_radius=rows["aim_radius"],
            fire=rows["fire"],
            alt=rows["alt"],
            wand=rows["wand"],
            workshop=_workshop(packet, self.settings.max_workshop_steps),
        )

    def decode(self, action: Action, packet: Packet) -> Command:
        """Force illegal indexes to 0 and select the head for the current mode."""
        mask = self.mask(packet)
        combat = np.array(action.combat, dtype=np.int64, copy=True)
        for index, name in enumerate(HEADS):
            choice = int(combat[index])
            if not mask.allows(name, choice):
                combat[index] = 0
        workshop = action.workshop if mask.allows("workshop", action.workshop) else _DONE
        if packet.mode == "workshop":
            return Command(
                seq=0,
                move=0,
                vert=0,
                aim_bin=0,
                aim_r=0,
                fire=0,
                alt=0,
                wand=0,
                cmd=workshop,
                repeat=0,
            )
        return Command(
            seq=0,
            move=int(combat[0]),
            vert=int(combat[1]),
            aim_bin=int(combat[2]),
            aim_r=int(combat[3]),
            fire=int(combat[4]),
            alt=int(combat[5]),
            wand=int(combat[6]),
            cmd=_NONE,
            repeat=self.settings.frame_skip,
        )


def _mask_wands(packet: Packet, allowed: npt.NDArray[np.bool_]) -> None:
    allowed[:] = False
    allowed[0] = True
    for slot in range(_WANDS):
        allowed[slot + 1] = bool(packet.wand_stats[slot, 0] > 0)


def _workshop(packet: Packet, limit: int) -> npt.NDArray[np.bool_]:
    """Legal workshop ops. Done is always legal. The shop opens only in workshop mode."""
    allowed = np.zeros(N_WORKSHOP, dtype=np.bool_)
    allowed[_DONE] = True
    if packet.mode != "workshop" or packet.workshop_steps >= limit:
        return allowed
    for index, perk in enumerate(packet.workshop_perk_ids[:_PERKS]):
        picked = float(packet.workshop_perks[index, _PICKED]) > 0
        if int(perk) > 0 and not picked:
            allowed[1 + index] = True
    reroll_cost = max(float(packet.workshop_perks[index, _COST]) for index in range(_PERKS))
    if packet.gold >= _gold(reroll_cost):
        allowed[_REROLL] = True
    for slot in range(_OFFERS):
        if ((packet.shop_mask >> slot) & 1) == 0:
            continue
        price = float(packet.workshop_spells[slot, _PRICE])
        if packet.gold >= _gold(price):
            allowed[_BUY + slot] = True
    return allowed


def _gold(normalized: float) -> int:
    """Undo the packet's gold scaling of one thousand."""
    return round(normalized * _GOLD_SCALE)
