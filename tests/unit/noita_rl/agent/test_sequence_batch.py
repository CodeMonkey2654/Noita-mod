# Copyright 2026 the Noita RL contributors.
"""Contiguous PPO sequence."""

from __future__ import annotations

import torch

from noita_rl.agent.observation import Observation
from noita_rl.agent.sequence_batch import SequenceBatch

from .support import blank, same, tiny_space

_TIME = 2
_BATCH = 1
_HEAD = 3


class TestSequenceBatch:
    """A sequence batch is time-major and keeps its validity mask."""

    def test_valid_mask_shape(self) -> None:
        """The validity mask lines up with the observation's time axis."""
        observation = blank(tiny_space(), _BATCH)
        stacked = _stack(observation, observation)
        valid = torch.ones(_TIME, _BATCH, dtype=torch.bool)
        batch = SequenceBatch(
            observation=stacked,
            combat=torch.zeros(_TIME, _BATCH, 7, dtype=torch.long),
            workshop=torch.zeros(_TIME, _BATCH, dtype=torch.long),
            hidden=torch.zeros(_BATCH, 4),
            done=torch.zeros(_TIME, _BATCH),
            mode=torch.zeros(_TIME, _BATCH, dtype=torch.long),
            privileged=torch.zeros(_TIME, _BATCH, 4),
            old_log_prob=torch.zeros(_TIME, _BATCH),
            old_value=torch.zeros(_TIME, _BATCH),
            advantage=torch.zeros(_TIME, _BATCH),
            returns=torch.zeros(_TIME, _BATCH),
            valid=valid,
            aux_target=torch.zeros(_TIME, _BATCH, _HEAD),
            move_mask=torch.ones(_TIME, _BATCH, _HEAD, dtype=torch.bool),
            vertical_mask=torch.ones(_TIME, _BATCH, _HEAD, dtype=torch.bool),
            aim_angle_mask=torch.ones(_TIME, _BATCH, _HEAD, dtype=torch.bool),
            aim_radius_mask=torch.ones(_TIME, _BATCH, _HEAD, dtype=torch.bool),
            fire_mask=torch.ones(_TIME, _BATCH, 2, dtype=torch.bool),
            alt_mask=torch.ones(_TIME, _BATCH, 5, dtype=torch.bool),
            wand_mask=torch.ones(_TIME, _BATCH, 5, dtype=torch.bool),
            workshop_mask=torch.ones(_TIME, _BATCH, _HEAD, dtype=torch.bool),
        )
        same(tuple(batch.valid.shape), (_TIME, _BATCH))
        same(tuple(batch.observation.player.shape), (_TIME, _BATCH, 64))


def _stack(left: Observation, right: Observation) -> Observation:
    return Observation(
        grid_fine=torch.stack((left.grid_fine, right.grid_fine)),
        grid_macro=torch.stack((left.grid_macro, right.grid_macro)),
        entities=torch.stack((left.entities, right.entities)),
        entity_type=torch.stack((left.entity_type, right.entity_type)),
        entity_mask=torch.stack((left.entity_mask, right.entity_mask)),
        entity_grid_pos=torch.stack((left.entity_grid_pos, right.entity_grid_pos)),
        wand_stats=torch.stack((left.wand_stats, right.wand_stats)),
        wand_spells=torch.stack((left.wand_spells, right.wand_spells)),
        wand_spell_charges=torch.stack((left.wand_spell_charges, right.wand_spell_charges)),
        items=torch.stack((left.items, right.items)),
        item_material=torch.stack((left.item_material, right.item_material)),
        player=torch.stack((left.player, right.player)),
        biome_id=torch.stack((left.biome_id, right.biome_id)),
        workshop_spells=torch.stack((left.workshop_spells, right.workshop_spells)),
        workshop_spell_ids=torch.stack((left.workshop_spell_ids, right.workshop_spell_ids)),
        workshop_perks=torch.stack((left.workshop_perks, right.workshop_perks)),
        workshop_perk_ids=torch.stack((left.workshop_perk_ids, right.workshop_perk_ids)),
        owned_perks=torch.stack((left.owned_perks, right.owned_perks)),
    )
