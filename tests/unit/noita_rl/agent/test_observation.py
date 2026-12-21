# Copyright 2026 the Noita RL contributors.
"""Batched actor observations."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from noita_rl.agent.observation import PLAYER_WIDTH, Observation
from noita_rl.environment.environment import Environment
from noita_rl.settings import Settings

from .support import actor_space, blank, same

_BATCH = 2
_CPU = torch.device("cpu")


def _time(observation: Observation) -> Observation:
    return replace(
        observation,
        grid_fine=observation.grid_fine.unsqueeze(0),
        grid_macro=observation.grid_macro.unsqueeze(0),
        entities=observation.entities.unsqueeze(0),
        entity_type=observation.entity_type.unsqueeze(0),
        entity_mask=observation.entity_mask.unsqueeze(0),
        entity_grid_pos=observation.entity_grid_pos.unsqueeze(0),
        wand_stats=observation.wand_stats.unsqueeze(0),
        wand_spells=observation.wand_spells.unsqueeze(0),
        wand_spell_charges=observation.wand_spell_charges.unsqueeze(0),
        items=observation.items.unsqueeze(0),
        item_material=observation.item_material.unsqueeze(0),
        player=observation.player.unsqueeze(0),
        biome_id=observation.biome_id.unsqueeze(0),
        workshop_spells=observation.workshop_spells.unsqueeze(0),
        workshop_spell_ids=observation.workshop_spell_ids.unsqueeze(0),
        workshop_perks=observation.workshop_perks.unsqueeze(0),
        workshop_perk_ids=observation.workshop_perk_ids.unsqueeze(0),
        owned_perks=observation.owned_perks.unsqueeze(0),
    )


class TestObservation:
    """Environment observations become one batched tensor per field."""

    def test_real_reset_observation_is_batched(self) -> None:
        """An unbatched environment observation gains a leading batch of 1."""
        env = Environment(Settings(_env_file=None))
        arrays, _info = env.reset(seed=0)
        observation = Observation.from_arrays(arrays, env.observation_space, _CPU)
        same(tuple(observation.player.shape), (1, PLAYER_WIDTH))
        same(tuple(observation.grid_fine.shape), (1, 64, 64))
        same(tuple(observation.entities.shape), (1, 64, 24))
        env.close()

    def test_stack_and_flatten_time(self) -> None:
        """A leading time axis flattens back to one batch."""
        flat, time, batch = _time(blank(actor_space(), _BATCH)).flatten_time()
        same(time, 1)
        same(batch, _BATCH)
        same(tuple(flat.player.shape), (_BATCH, PLAYER_WIDTH))

    def test_missing_key_is_rejected(self) -> None:
        """A mapping without a required leaf raises."""
        with pytest.raises(KeyError):
            Observation.from_arrays({}, actor_space(), _CPU)
