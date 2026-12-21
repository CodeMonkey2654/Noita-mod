# Copyright 2026 the Noita RL contributors.
"""Round-trip and checksum tests for the observation packet."""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pytest
from lupa.lua51 import LuaRuntime  # ty: ignore[import-not-found]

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


def test_mark_desync_restamps_a_full_frame(tmp_path: Path) -> None:
    """A 19454-byte frame is marked desync without a LuaJIT-sized string.byte slice."""
    original = Packet.zeros(seq=7)
    raw = bytearray(original.encode())
    raw[400] = 9
    covered = bytes(raw[:12] + raw[16:])
    raw[12:16] = (zlib.crc32(covered) & 0xFFFFFFFF).to_bytes(4, "little")
    assert len(raw) == PACKET_SIZE
    source = tmp_path / "frame.bin"
    marked_path = tmp_path / "marked.bin"
    source.write_bytes(raw)
    packet_lua = Path(__file__).resolve().parents[4] / "mod" / "files" / "agent" / "packet.lua"
    lua = LuaRuntime(unpack_returned_tuples=True)
    lua.execute("""
        bit = {}
        function bit.bxor(a, b)
            a, b = a % 4294967296, b % 4294967296
            local r, p = 0, 1
            for _ = 1, 32 do
                local x, y = a % 2, b % 2
                if x ~= y then r = r + p end
                a, b, p = (a - x) / 2, (b - y) / 2, p * 2
            end
            if r >= 2147483648 then r = r - 4294967296 end
            return r
        end
    """)
    lua.execute(f"Packet = dofile([[{packet_lua.as_posix()}]])")
    lua.execute(f"""
        local input = io.open([[{source.as_posix()}]], "rb")
        local frame = input:read("*a")
        input:close()
        assert(#frame == 19454)
        local wide_ok = pcall(function() return frame:byte(1, #frame) end)
        assert(wide_ok == false)
        local marked = Packet.mark_desync(frame)
        assert(#marked == 19454)
        assert(marked:byte(23) == 4)
        assert(marked:sub(1, 4) == "NRCH")
        assert(marked:byte(401) == 9)
        local output = io.open([[{marked_path.as_posix()}]], "wb")
        output:write(marked)
        output:close()
    """)
    after = marked_path.read_bytes()
    changed = {
        index for index, (left, right) in enumerate(zip(raw, after, strict=True)) if left != right
    }
    assert changed <= {12, 13, 14, 15, 22}
    restored = Packet.decode(after)
    assert restored.outcome == "desync"
    assert restored.seq == original.seq
    assert restored.frame == original.frame
    assert restored.frame_delta == original.frame_delta


def test_layout_covers_the_file_without_the_material_table() -> None:
    """The byte table is contiguous and the content table is not in the packet."""
    assert LAYOUT[-1][1] + LAYOUT[-1][2] == PACKET_SIZE
    assert MATERIAL_PROPERTIES.shape == (24, 6)
    names = [name for name, _offset, _size in LAYOUT]
    assert names[-1] == "privileged_state"
