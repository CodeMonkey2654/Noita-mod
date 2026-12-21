# Copyright 2026 the Noita RL contributors.
"""Ordered wand sequences."""

from __future__ import annotations

from dataclasses import replace

import torch

from noita_rl.agent.loadout_encoder import LoadoutEncoder

from .support import actor_space, blank, check, same

_INVENTORY = 96
_PLAYER = 96
_TRIGGER = 3
_MODIFIER = 9
_PROJECTILE = 12


class TestLoadoutEncoder:
    """Spell order survives the 1-D convolution."""

    def test_spell_order_changes_the_loadout(self) -> None:
        """Swapping a trigger and its projectile changes the inventory vector."""
        torch.manual_seed(0)
        encoder = LoadoutEncoder(actor_space())
        same(encoder.inventory_dim, _INVENTORY)
        same(encoder.player_dim, _PLAYER)
        check(isinstance(encoder.spell_conv, torch.nn.Conv1d), "spells are not convolved")
        observation = blank(actor_space())
        spells = observation.wand_spells.clone()
        spells[0, 0, 0] = _TRIGGER
        spells[0, 0, 1] = _MODIFIER
        spells[0, 0, 2] = _PROJECTILE
        ordered = encoder(replace(observation, wand_spells=spells))
        swapped = spells.clone()
        swapped[0, 0, 0] = _PROJECTILE
        swapped[0, 0, 2] = _TRIGGER
        other = encoder(replace(observation, wand_spells=swapped))
        check(not torch.allclose(ordered[0], other[0]), "spell order was ignored")
