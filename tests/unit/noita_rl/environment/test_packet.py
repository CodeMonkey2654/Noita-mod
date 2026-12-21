# Copyright 2026 the Noita RL contributors.
"""Round-trip and checksum tests for the observation packet."""

from __future__ import annotations

import numpy as np
import pytest

from noita_rl.environment.material_table import MATERIAL_PROPERTIES
from noita_rl.environment.packet import LAYOUT, MAGIC, PACKET_SIZE, VERSION, Packet


def test_round_trip_preserves_fields() -> None:
    """Encode and decode return the same packet, including a changed grid cell."""
    packet = Packet.zeros(seq=9)
    grid = np.array(packet.grid_fine, copy=True)
    rock = np.uint8(12)
    grid[0, 0] = rock
    player = np.array(packet.player, copy=True)
    player[0] = np.float32(1.5)
    updated = Packet(
        seq=9,
        frame=4,
        frame_delta=4,
        outcome="clear",
        mode="workshop",
        biome_id=3,
        max_depth_px=128,
        kills=2,
        cleared=True,
        gold=10,
        grid_fine=grid,
        grid_macro=packet.grid_macro,
        entities=packet.entities,
        entity_type=packet.entity_type,
        entity_mask=packet.entity_mask,
        entity_grid_pos=packet.entity_grid_pos,
        wand_stats=packet.wand_stats,
        wand_spells=packet.wand_spells,
        wand_spell_charges=packet.wand_spell_charges,
        items=packet.items,
        item_material=packet.item_material,
        player=player,
        workshop_spells=packet.workshop_spells,
        workshop_spell_ids=packet.workshop_spell_ids,
        workshop_perks=packet.workshop_perks,
        workshop_perk_ids=packet.workshop_perk_ids,
        owned_perks=packet.owned_perks,
        privileged_state=packet.privileged_state,
    )
    restored = Packet.decode(updated.encode())
    assert restored.same(updated)
    assert restored.grid_fine[0, 0] == rock
    assert restored.player[0] == player[0]


def test_checksum_rejects_corruption() -> None:
    """Flipping a payload byte fails CRC32 verification."""
    raw = bytearray(Packet.zeros().encode())
    assert raw[:4] == MAGIC
    assert int.from_bytes(raw[4:6], "little") == VERSION
    raw[80] ^= 0x01
    with pytest.raises(ValueError, match="checksum"):
        Packet.decode(bytes(raw))


def test_layout_covers_the_file_without_the_material_table() -> None:
    """The byte table is contiguous and the content table is not in the packet."""
    assert LAYOUT[-1][1] + LAYOUT[-1][2] == PACKET_SIZE
    assert MATERIAL_PROPERTIES.shape == (24, 6)
    names = [name for name, _offset, _size in LAYOUT]
    assert names[-1] == "privileged_state"
