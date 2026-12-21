# Copyright 2026 the Noita RL contributors.
"""Actor observation matches the locked indexes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from noita_rl.environment.observation import KEYS
from noita_rl.environment.observation_encoder import (
    P_DEPTH,
    P_SLOT,
    P_STAIN,
    P_VX,
    ObservationEncoder,
    build_player,
)
from noita_rl.environment.packet import Packet
from noita_rl.environment.player_state import PlayerState

_LIMIT = 10.0


def test_player_indexes_match_decision_01() -> None:
    """Vx, depth, the slot one-hot, and the first stain land on the locked indexes."""
    player = build_player(
        PlayerState(
            vx=200.0,
            depth_px=2000.0,
            active_slot=2,
            stains=np.ones(16, dtype=np.float32),
        ),
    )
    assert player.shape == (64,)
    assert player[P_VX] == np.float32(1.0)
    assert player[P_DEPTH] == np.float32(1.0)
    assert player[P_SLOT + 2] == np.float32(1.0)
    assert player[P_STAIN] == np.float32(1.0)
    assert "x" not in KEYS


def test_privileged_state_is_not_an_actor_tensor() -> None:
    """Changing privileged state does not change the actor observation."""
    encoder = ObservationEncoder()
    left = Packet.zeros()
    privileged = np.ones(64, dtype=np.float32)
    right = Packet(
        seq=0,
        grid_fine=left.grid_fine,
        grid_macro=left.grid_macro,
        entities=left.entities,
        entity_type=left.entity_type,
        entity_mask=left.entity_mask,
        entity_grid_pos=left.entity_grid_pos,
        wand_stats=left.wand_stats,
        wand_spells=left.wand_spells,
        wand_spell_charges=left.wand_spell_charges,
        items=left.items,
        item_material=left.item_material,
        player=left.player,
        workshop_spells=left.workshop_spells,
        workshop_spell_ids=left.workshop_spell_ids,
        workshop_perks=left.workshop_perks,
        workshop_perk_ids=left.workshop_perk_ids,
        owned_perks=left.owned_perks,
        privileged_state=privileged,
    )
    encoded_left = encoder.encode(left)
    encoded_right = encoder.encode(right)
    for key in KEYS:
        assert np.array_equal(encoded_left[key], encoded_right[key])
    assert not np.array_equal(encoder.privileged(left), encoder.privileged(right))
    assert "privileged_state" not in encoder.observation_space.spaces


def test_workshop_records_are_zero_during_combat() -> None:
    """Combat observations zero the Holy Mountain tensors."""
    base = Packet.zeros()
    spells = np.ones((64, 12), dtype=np.float32)
    packet = Packet(
        seq=0,
        mode="combat",
        grid_fine=base.grid_fine,
        grid_macro=base.grid_macro,
        entities=base.entities,
        entity_type=base.entity_type,
        entity_mask=base.entity_mask,
        entity_grid_pos=base.entity_grid_pos,
        wand_stats=base.wand_stats,
        wand_spells=base.wand_spells,
        wand_spell_charges=base.wand_spell_charges,
        items=base.items,
        item_material=base.item_material,
        player=base.player,
        workshop_spells=spells,
        workshop_spell_ids=base.workshop_spell_ids,
        workshop_perks=base.workshop_perks,
        workshop_perk_ids=base.workshop_perk_ids,
        owned_perks=base.owned_perks,
        privileged_state=base.privileged_state,
    )
    encoded = ObservationEncoder().encode(packet)
    assert np.all(encoded["workshop_spells"] == 0)


def test_nonfinite_values_are_scrubbed_into_the_declared_range() -> None:
    """NaN and infinities become finite values inside [-10, 10]."""
    base = Packet.zeros()
    player = np.array(base.player, copy=True)
    entities = np.array(base.entities, copy=True)
    wands = np.array(base.wand_stats, copy=True)
    items = np.array(base.items, copy=True)
    privileged = np.array(base.privileged_state, copy=True)
    player[0] = np.nan
    entities[0, 0] = np.inf
    wands[0, 0] = -np.inf
    items[0, 0] = np.float32(40.0)
    privileged[0] = np.nan
    packet = replace(
        base,
        player=player,
        entities=entities,
        wand_stats=wands,
        items=items,
        privileged_state=privileged,
    )
    encoder = ObservationEncoder()
    encoded = encoder.encode(packet)
    assert encoded["player"][0] == np.float32(0.0)
    assert encoded["entities"][0, 0] == np.float32(_LIMIT)
    assert encoded["wand_stats"][0, 0] == np.float32(-_LIMIT)
    assert encoded["items"][0, 0] == np.float32(_LIMIT)
    assert encoder.privileged(packet)[0] == np.float32(0.0)
    for key in ("player", "entities", "wand_stats", "items"):
        assert np.isfinite(encoded[key]).all()
        assert float(np.max(np.abs(encoded[key]))) <= _LIMIT


def test_time_to_closest_approach_uses_a_ninety_frame_window() -> None:
    """A 45-frame intercept is halfway through the 1.5 second horizon."""
    base = Packet.zeros()
    entities = np.zeros_like(base.entities)
    entities[0, 0] = np.float32(90.0 / 384.0)
    entities[0, 5] = np.float32(-2.0 / 200.0)
    packet = replace(base, entities=entities)
    encoded = ObservationEncoder().encode(packet)
    assert encoded["entities"][0, 13] == np.float32(0.5)
