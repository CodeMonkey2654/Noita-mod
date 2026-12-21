# Copyright 2026 the Noita RL contributors.
"""Auxiliary targets from successive observations."""

from __future__ import annotations

from dataclasses import replace

import torch

from noita_rl.agent.auxiliary_readout import AuxiliaryReadout, auxiliary_target
from noita_rl.agent.observation import HP_INDEX, MANA_STAT, WAND_ONEHOT_START

from .support import blank, same, tensor_equal, tiny_space

_BATCH = 1
_AUX = 3
_HIDDEN = 8
_HP = 0.25
_MANA = 0.5
_HAZARD = 0.4
_STAIN = 24


class TestAuxiliaryReadout:
    """The readout predicts health, mana, and hazard from the GRU state."""

    def test_target_uses_hp_mana_and_hazard(self) -> None:
        """The target is the change in health, the next mana, and the hazard."""
        space = tiny_space()
        current = blank(space)
        following = blank(space)
        current_player = current.player.clone()
        next_player = following.player.clone()
        current_player[0, HP_INDEX] = 1.0
        next_player[0, HP_INDEX] = _HP
        next_player[0, _STAIN] = _HAZARD
        next_player[0, WAND_ONEHOT_START] = 1.0
        stats = following.wand_stats.clone()
        stats[0, 0, MANA_STAT] = _MANA
        target = auxiliary_target(
            replace(current, player=current_player),
            replace(following, player=next_player, wand_stats=stats),
        )
        tensor_equal(target, torch.tensor([[_HP - 1.0, _MANA, _HAZARD]]))

    def test_readout_width_is_three(self) -> None:
        """The linear head emits the three auxiliary channels."""
        head = AuxiliaryReadout(_HIDDEN)
        same(head.out_dim, _AUX)
        same(tuple(head(torch.zeros(_BATCH, _HIDDEN)).shape), (_BATCH, _AUX))
