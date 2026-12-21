# Copyright 2026 the Noita RL contributors.
"""Check Lua frames against the environment packet decoder."""

from __future__ import annotations

import json
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn

from noita_rl.environment.packet import PACKET_SIZE, Packet

HEADER_BYTES = 16
CRC_AT = 12
CRC_LEN = 4
SCALAR_FORMAT = "<IHBBqHHiHHffi8BhHH"
SCALAR_BYTES = 54
ARRAY_AT = HEADER_BYTES + SCALAR_BYTES
PAIR_LEN = 2
ECHO_LEN = 8
FIXTURE_COUNT = 4
OWNED_COUNT = 64
WORKSHOP_AT = 15430
OWNED_END = 19198
MAGIC = b"NRCH"
VERSION = 5
KIND = Literal["u8", "f32", "i64"]
OUTCOMES = ("", "death", "clear", "timeout", "desync")
MODES = ("combat", "workshop")


@dataclass(frozen=True, slots=True)
class Section:
    """One payload array."""

    name: str
    count: int
    kind: KIND


SECTIONS: tuple[Section, ...] = (
    Section("grid_fine", 64 * 64, "u8"),
    Section("grid_macro", 2 * 32 * 32, "u8"),
    Section("entities", 64 * 24, "f32"),
    Section("entity_type", 64, "i64"),
    Section("entity_mask", 64, "u8"),
    Section("entity_grid_pos", 64 * 2, "f32"),
    Section("wand_stats", 4 * 16, "f32"),
    Section("wand_spells", 4 * 26, "i64"),
    Section("wand_spell_charges", 4 * 26, "f32"),
    Section("items", 4 * 12, "f32"),
    Section("item_material", 4, "i64"),
    Section("player", 64, "f32"),
    Section("workshop_spells", 64 * 12, "f32"),
    Section("workshop_spell_ids", 64, "i64"),
    Section("workshop_perks", 3 * 8, "f32"),
    Section("workshop_perk_ids", 3, "i64"),
    Section("owned_perks", 64, "u8"),
    Section("privileged", 64, "f32"),
)


def fail(message: str) -> NoReturn:
    """Stop the check."""
    raise SystemExit(message)


def as_object(value: object, label: str) -> dict[str, object]:
    """Require a JSON object."""
    if not isinstance(value, dict):
        fail(f"{label} must be an object")
    checked: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            fail(f"{label} has a non-string key")
        checked[key] = item
    return checked


def as_int(value: object, label: str) -> int:
    """Require a JSON integer."""
    if isinstance(value, bool) or not isinstance(value, int):
        fail(f"{label} must be an integer")
    return value


def as_float(value: object, label: str) -> float:
    """Require a JSON number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(f"{label} must be a number")
    return float(value)


def as_bool(value: object, label: str) -> bool:
    """Require a JSON boolean."""
    if not isinstance(value, bool):
        fail(f"{label} must be a boolean")
    return value


def as_pairs(value: object, label: str) -> tuple[tuple[int, float], ...]:
    """Require a list of [index, value] pairs."""
    if not isinstance(value, list):
        fail(f"{label} must be a list")
    pairs: list[tuple[int, float]] = []
    for item in value:
        if not isinstance(item, list) or len(item) != PAIR_LEN:
            fail(f"{label} entries must be pairs")
        pairs.append((as_int(item[0], label), as_float(item[1], label)))
    return tuple(pairs)


def as_echo(value: object) -> tuple[int, ...]:
    """Require eight echoed command bytes."""
    if not isinstance(value, list) or len(value) != ECHO_LEN:
        fail("echo must hold 8 integers")
    return tuple(as_int(item, "echo") for item in value)


def expand(pairs: tuple[tuple[int, float], ...], count: int, label: str) -> tuple[float, ...]:
    """Fill a dense array from sparse pairs."""
    values = [0.0] * count
    for index, number in pairs:
        if index < 0 or index >= count:
            fail(f"{label} index {index} is outside 0..{count - 1}")
        values[index] = number
    return tuple(values)


def pack_numbers(values: tuple[float, ...], kind: KIND) -> bytes:
    """Pack one homogeneous array."""
    if kind == "u8":
        return bytes(int(value) & 255 for value in values)
    if kind == "i64":
        return b"".join(struct.pack("<q", int(value)) for value in values)
    return b"".join(struct.pack("<f", value) for value in values)


def header_bytes(header: dict[str, object]) -> bytes:
    """Pack the 16-byte prefix and the 54-byte scalar block. CRC is left zero."""
    died = 1 if as_bool(header["died"], "died") else 0
    cleared = 2 if as_bool(header["cleared"], "cleared") else 0
    prefix = MAGIC + struct.pack("<H", VERSION) + b"\x00\x00"
    prefix += struct.pack("<I", as_int(header["seq"], "seq")) + b"\x00\x00\x00\x00"
    scalars = struct.pack(
        SCALAR_FORMAT,
        as_int(header["frame"], "frame"),
        as_int(header["frame_delta"], "frame_delta"),
        as_int(header["outcome"], "outcome"),
        as_int(header["mode"], "mode"),
        as_int(header["biome_id"], "biome_id"),
        as_int(header["enabled_heads"], "enabled_heads"),
        as_int(header["alt_legal"], "alt_legal"),
        as_int(header["max_depth_px"], "max_depth_px"),
        as_int(header["kills"], "kills"),
        died | cleared,
        as_float(header["damage_dealt"], "damage_dealt"),
        as_float(header["damage_taken"], "damage_taken"),
        as_int(header["gold"], "gold"),
        *as_echo(header["echo"]),
        as_int(header["echo_cmd"], "echo_cmd"),
        as_int(header["workshop_steps"], "workshop_steps"),
        as_int(header["shop_mask"], "shop_mask"),
    )
    return prefix + scalars


def stamp(body: bytearray) -> bytes:
    """Write CRC32 over every byte except the checksum field."""
    covered = bytes(body[:CRC_AT] + body[CRC_AT + CRC_LEN :])
    digest = zlib.crc32(covered) & 0xFFFFFFFF
    struct.pack_into("<I", body, CRC_AT, digest)
    return bytes(body)


def expected_packet(fixture: dict[str, object]) -> bytes:
    """Rebuild one frame from the manifest."""
    parts = [header_bytes(as_object(fixture["header"], "header"))]
    parts.extend(
        pack_numbers(
            expand(as_pairs(fixture[section.name], section.name), section.count, section.name),
            section.kind,
        )
        for section in SECTIONS
    )
    body = bytearray(b"".join(parts))
    if len(body) != PACKET_SIZE:
        fail(f"rebuilt frame is {len(body)} bytes")
    return stamp(body)


def first_mismatch(left: bytes, right: bytes) -> int:
    """Return the first byte index where two frames differ."""
    for index, (got, want) in enumerate(zip(left, right, strict=True)):
        if got != want:
            return index
    return -1


def check_decoded(name: str, packet: Packet, header: dict[str, object]) -> None:
    """Confirm the decoder saw the manifest header."""
    if packet.seq != as_int(header["seq"], "seq"):
        fail(f"{name} seq did not decode")
    if packet.mode != MODES[as_int(header["mode"], "mode")]:
        fail(f"{name} mode did not decode")
    if packet.outcome != OUTCOMES[as_int(header["outcome"], "outcome")]:
        fail(f"{name} outcome did not decode")
    if packet.frame_delta != as_int(header["frame_delta"], "frame_delta"):
        fail(f"{name} frame_delta did not decode")
    if packet.echo_cmd != as_int(header["echo_cmd"], "echo_cmd"):
        fail(f"{name} echo_cmd did not decode")
    if packet.mode == "combat" and int(packet.workshop_spells.sum()) != 0:
        fail(f"{name} kept workshop spells in combat")
    if packet.mode == "workshop" and packet.frame_delta != 0:
        fail(f"{name} advanced frames inside the workshop")
    if len(packet.owned_perks) != OWNED_COUNT:
        fail(f"{name} owned_perks length is {len(packet.owned_perks)}")


def reject(name: str, data: bytes) -> None:
    """Require the packet decoder to refuse a bad frame."""
    try:
        Packet.decode(data)
    except ValueError:
        return
    fail(f"{name} was accepted")


def check_frame(folder: Path, fixture: dict[str, object]) -> None:
    """Compare one Lua frame to the struct rebuild and to the packet decoder."""
    name = fixture["name"]
    if not isinstance(name, str):
        fail("fixture name must be a string")
    data = (folder / f"{name}.bin").read_bytes()
    if len(data) != PACKET_SIZE or data[:4] != MAGIC or data[4] != VERSION:
        fail(f"{name} is not a {PACKET_SIZE}-byte NRCH frame")
    rebuilt = expected_packet(fixture)
    mismatch = first_mismatch(rebuilt, data)
    if mismatch >= 0:
        fail(f"{name} differs at byte {mismatch}")
    packet = Packet.decode(data)
    if packet.encode() != data:
        fail(f"{name} did not round-trip")
    if packet.mode == "combat" and any(data[WORKSHOP_AT:OWNED_END]):
        fail(f"{name} left workshop bytes set")
    check_decoded(name, packet, as_object(fixture["header"], "header"))
    flipped = bytearray(data)
    flipped[ARRAY_AT] ^= 1
    reject(f"{name} crc", bytes(flipped))
    reject(f"{name} truncated", data[:ARRAY_AT])


def main() -> None:
    """Verify every golden frame next to this script."""
    if struct.calcsize(SCALAR_FORMAT) != SCALAR_BYTES or ARRAY_AT != HEADER_BYTES + SCALAR_BYTES:
        fail("scalar block is not 54 bytes")
    folder = Path(__file__).resolve().parent
    text = (folder / "manifest.json").read_text(encoding="utf-8")
    manifest = as_object(json.loads(text), "manifest")
    if as_int(manifest["packet_bytes"], "packet_bytes") != PACKET_SIZE:
        fail("manifest packet size does not match the decoder")
    fixtures = manifest["fixtures"]
    if not isinstance(fixtures, list) or len(fixtures) != FIXTURE_COUNT:
        fail("manifest must list four fixtures")
    for item in fixtures:
        check_frame(folder, as_object(item, "fixture"))
    sys.stdout.write(f"packet ok: 4 frames, {PACKET_SIZE} bytes, decoder match\n")


if __name__ == "__main__":
    main()
