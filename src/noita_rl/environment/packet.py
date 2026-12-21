# Copyright 2026 the Noita RL contributors.
"""Lockstep observation packet. CRC32 covers every byte except the checksum field."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

MAGIC = b"NRCH"
VERSION = 5
HEADER_SIZE = 16
_CRC_AT = 12
_SEQ_AT = 8
_VERSION_AT = 4
_MATERIAL_MAX = 23
_SPELL_MAX = 511
_TYPE_MAX = 255
_BIOME_MAX = 31

Outcome = Literal["", "death", "clear", "timeout", "desync"]
Mode = Literal["combat", "workshop"]
_OUTCOMES: tuple[Outcome, ...] = ("", "death", "clear", "timeout", "desync")
_MODES: tuple[Mode, ...] = ("combat", "workshop")

_SCALAR = struct.Struct("<IHBBqHHiHHffi8BhHH")
SCALAR_SIZE = _SCALAR.size
ARRAY_AT = HEADER_SIZE + SCALAR_SIZE

_Array = tuple[str, tuple[int, ...], np.dtype[np.generic]]


def _spec() -> tuple[_Array, ...]:
    u8 = np.dtype(np.uint8)
    f32 = np.dtype(np.float32)
    i64 = np.dtype(np.int64)
    return (
        ("grid_fine", (64, 64), u8),
        ("grid_macro", (2, 32, 32), u8),
        ("entities", (64, 24), f32),
        ("entity_type", (64,), i64),
        ("entity_mask", (64,), u8),
        ("entity_grid_pos", (64, 2), f32),
        ("wand_stats", (4, 16), f32),
        ("wand_spells", (4, 26), i64),
        ("wand_spell_charges", (4, 26), f32),
        ("items", (4, 12), f32),
        ("item_material", (4,), i64),
        ("player", (64,), f32),
        ("workshop_spells", (64, 12), f32),
        ("workshop_spell_ids", (64,), i64),
        ("workshop_perks", (3, 8), f32),
        ("workshop_perk_ids", (3,), i64),
        ("owned_perks", (64,), u8),
        ("privileged_state", (64,), f32),
    )


def _offsets() -> tuple[tuple[str, int, int], ...]:
    cursor = ARRAY_AT
    rows: list[tuple[str, int, int]] = [
        ("magic", 0, 4),
        ("version", _VERSION_AT, 2),
        ("header_pad", 6, 2),
        ("seq", _SEQ_AT, 4),
        ("crc32", _CRC_AT, 4),
        ("scalars", HEADER_SIZE, SCALAR_SIZE),
    ]
    for name, shape, dtype in _spec():
        size = int(np.prod(shape)) * int(dtype.itemsize)
        rows.append((name, cursor, size))
        cursor += size
    return tuple(rows)


LAYOUT = _offsets()
PACKET_SIZE = LAYOUT[-1][1] + LAYOUT[-1][2]


def _owned(
    array: npt.NDArray[np.generic],
    shape: tuple[int, ...],
    dtype: np.dtype[np.generic],
    label: str,
) -> npt.NDArray[np.generic]:
    if array.shape != shape or array.dtype != dtype:
        message = f"{label} must be {dtype} {shape}"
        raise ValueError(message)
    copied = np.array(array, dtype=dtype, copy=True)
    copied.setflags(write=False)
    return copied


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Packet:
    """One observation frame, including critic-only privileged state."""

    seq: int
    frame: int = 0
    frame_delta: int = 4
    outcome: Outcome = ""
    mode: Mode = "combat"
    biome_id: int = 0
    enabled_heads: int = 0x7F
    alt_legal: int = 0x1F
    max_depth_px: int = 0
    kills: int = 0
    cleared: bool = False
    died: bool = False
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    gold: int = 0
    echo_move: int = 0
    echo_vert: int = 0
    echo_aim: int = 0
    echo_radius: int = 0
    echo_fire: int = 0
    echo_alt: int = 0
    echo_wand: int = 0
    echo_repeat: int = 4
    echo_cmd: int = -1
    workshop_steps: int = 0
    shop_mask: int = 0
    grid_fine: npt.NDArray[np.uint8]
    grid_macro: npt.NDArray[np.uint8]
    entities: npt.NDArray[np.float32]
    entity_type: npt.NDArray[np.int64]
    entity_mask: npt.NDArray[np.uint8]
    entity_grid_pos: npt.NDArray[np.float32]
    wand_stats: npt.NDArray[np.float32]
    wand_spells: npt.NDArray[np.int64]
    wand_spell_charges: npt.NDArray[np.float32]
    items: npt.NDArray[np.float32]
    item_material: npt.NDArray[np.int64]
    player: npt.NDArray[np.float32]
    workshop_spells: npt.NDArray[np.float32]
    workshop_spell_ids: npt.NDArray[np.int64]
    workshop_perks: npt.NDArray[np.float32]
    workshop_perk_ids: npt.NDArray[np.int64]
    owned_perks: npt.NDArray[np.uint8]
    privileged_state: npt.NDArray[np.float32]

    def __post_init__(self) -> None:
        """Reject arrays that are not the locked shapes."""
        for name, shape, dtype in _spec():
            value = getattr(self, name)
            if not isinstance(value, np.ndarray):
                message = f"{name} must be a numpy array"
                raise TypeError(message)
            object.__setattr__(self, name, _owned(value, shape, dtype, name))
        _check_ranges(self)

    @classmethod
    def zeros(cls, seq: int = 0) -> Packet:
        """Return a legal combat packet filled with zeros."""
        return cls(
            seq=seq,
            grid_fine=np.zeros((64, 64), dtype=np.uint8),
            grid_macro=np.zeros((2, 32, 32), dtype=np.uint8),
            entities=np.zeros((64, 24), dtype=np.float32),
            entity_type=np.zeros(64, dtype=np.int64),
            entity_mask=np.zeros(64, dtype=np.uint8),
            entity_grid_pos=np.zeros((64, 2), dtype=np.float32),
            wand_stats=np.zeros((4, 16), dtype=np.float32),
            wand_spells=np.zeros((4, 26), dtype=np.int64),
            wand_spell_charges=np.zeros((4, 26), dtype=np.float32),
            items=np.zeros((4, 12), dtype=np.float32),
            item_material=np.zeros(4, dtype=np.int64),
            player=np.zeros(64, dtype=np.float32),
            workshop_spells=np.zeros((64, 12), dtype=np.float32),
            workshop_spell_ids=np.zeros(64, dtype=np.int64),
            workshop_perks=np.zeros((3, 8), dtype=np.float32),
            workshop_perk_ids=np.zeros(3, dtype=np.int64),
            owned_perks=np.zeros(64, dtype=np.uint8),
            privileged_state=np.zeros(64, dtype=np.float32),
        )

    def encode(self) -> bytes:
        """Serialize the packet, then store CRC32 at bytes 12..16."""
        buf = bytearray(PACKET_SIZE)
        buf[0:4] = MAGIC
        struct.pack_into("<H", buf, _VERSION_AT, VERSION)
        struct.pack_into("<I", buf, _SEQ_AT, self.seq)
        struct.pack_into(
            _SCALAR.format,
            buf,
            HEADER_SIZE,
            self.frame,
            self.frame_delta,
            _OUTCOMES.index(self.outcome),
            _MODES.index(self.mode),
            self.biome_id,
            self.enabled_heads,
            self.alt_legal,
            self.max_depth_px,
            self.kills,
            (int(self.cleared) << 1) | int(self.died),
            self.damage_dealt,
            self.damage_taken,
            self.gold,
            self.echo_move,
            self.echo_vert,
            self.echo_aim,
            self.echo_radius,
            self.echo_fire,
            self.echo_alt,
            self.echo_wand,
            self.echo_repeat,
            self.echo_cmd,
            self.workshop_steps,
            self.shop_mask,
        )
        cursor = ARRAY_AT
        for name, _shape, dtype in _spec():
            raw = np.asarray(getattr(self, name), dtype=dtype).tobytes()
            buf[cursor : cursor + len(raw)] = raw
            cursor += len(raw)
        digest = _crc(buf)
        struct.pack_into("<I", buf, _CRC_AT, digest)
        return bytes(buf)

    @classmethod
    def decode(cls, data: bytes) -> Packet:
        """Decode one frame. A bad magic, version, or CRC32 raises ValueError."""
        if len(data) != PACKET_SIZE:
            message = f"packet must be {PACKET_SIZE} bytes"
            raise ValueError(message)
        if data[:4] != MAGIC:
            message = "packet magic is not NRCH"
            raise ValueError(message)
        version = struct.unpack_from("<H", data, _VERSION_AT)[0]
        if version != VERSION:
            message = f"packet version {version} is not {VERSION}"
            raise ValueError(message)
        stored = struct.unpack_from("<I", data, _CRC_AT)[0]
        if stored != _crc(bytearray(data)):
            message = "checksum mismatch"
            raise ValueError(message)
        seq = struct.unpack_from("<I", data, _SEQ_AT)[0]
        scalars = _SCALAR.unpack_from(data, HEADER_SIZE)
        arrays: dict[str, npt.NDArray[np.generic]] = {}
        cursor = ARRAY_AT
        for name, shape, dtype in _spec():
            size = int(np.prod(shape)) * int(dtype.itemsize)
            view = np.frombuffer(data[cursor : cursor + size], dtype=dtype)
            arrays[name] = view.reshape(shape).copy()
            cursor += size
        flags = int(scalars[9])
        return cls(
            seq=int(seq),
            frame=int(scalars[0]),
            frame_delta=int(scalars[1]),
            outcome=_OUTCOMES[int(scalars[2])],
            mode=_MODES[int(scalars[3])],
            biome_id=int(scalars[4]),
            enabled_heads=int(scalars[5]),
            alt_legal=int(scalars[6]),
            max_depth_px=int(scalars[7]),
            kills=int(scalars[8]),
            cleared=bool(flags & 2),
            died=bool(flags & 1),
            damage_dealt=float(scalars[10]),
            damage_taken=float(scalars[11]),
            gold=int(scalars[12]),
            echo_move=int(scalars[13]),
            echo_vert=int(scalars[14]),
            echo_aim=int(scalars[15]),
            echo_radius=int(scalars[16]),
            echo_fire=int(scalars[17]),
            echo_alt=int(scalars[18]),
            echo_wand=int(scalars[19]),
            echo_repeat=int(scalars[20]),
            echo_cmd=int(scalars[21]),
            workshop_steps=int(scalars[22]),
            shop_mask=int(scalars[23]),
            grid_fine=_as_u8(arrays["grid_fine"], (64, 64)),
            grid_macro=_as_u8(arrays["grid_macro"], (2, 32, 32)),
            entities=_as_f32(arrays["entities"], (64, 24)),
            entity_type=_as_i64(arrays["entity_type"], (64,)),
            entity_mask=_as_u8(arrays["entity_mask"], (64,)),
            entity_grid_pos=_as_f32(arrays["entity_grid_pos"], (64, 2)),
            wand_stats=_as_f32(arrays["wand_stats"], (4, 16)),
            wand_spells=_as_i64(arrays["wand_spells"], (4, 26)),
            wand_spell_charges=_as_f32(arrays["wand_spell_charges"], (4, 26)),
            items=_as_f32(arrays["items"], (4, 12)),
            item_material=_as_i64(arrays["item_material"], (4,)),
            player=_as_f32(arrays["player"], (64,)),
            workshop_spells=_as_f32(arrays["workshop_spells"], (64, 12)),
            workshop_spell_ids=_as_i64(arrays["workshop_spell_ids"], (64,)),
            workshop_perks=_as_f32(arrays["workshop_perks"], (3, 8)),
            workshop_perk_ids=_as_i64(arrays["workshop_perk_ids"], (3,)),
            owned_perks=_as_u8(arrays["owned_perks"], (64,)),
            privileged_state=_as_f32(arrays["privileged_state"], (64,)),
        )

    def same(self, other: Packet) -> bool:
        """Return whether two packets carry the same values."""
        if self.seq != other.seq or self.frame != other.frame or self.mode != other.mode:
            return False
        if self.outcome != other.outcome or self.biome_id != other.biome_id:
            return False
        for name, _shape, _dtype in _spec():
            if not np.array_equal(getattr(self, name), getattr(other, name)):
                return False
        return True


def _as_u8(array: npt.NDArray[np.generic], shape: tuple[int, ...]) -> npt.NDArray[np.uint8]:
    return np.array(array, dtype=np.uint8, copy=True).reshape(shape)


def _as_f32(array: npt.NDArray[np.generic], shape: tuple[int, ...]) -> npt.NDArray[np.float32]:
    return np.array(array, dtype=np.float32, copy=True).reshape(shape)


def _as_i64(array: npt.NDArray[np.generic], shape: tuple[int, ...]) -> npt.NDArray[np.int64]:
    return np.array(array, dtype=np.int64, copy=True).reshape(shape)


def _crc(buf: bytearray | bytes) -> int:
    payload = bytes(buf[:_CRC_AT] + buf[_CRC_AT + 4 :])
    return zlib.crc32(payload) & 0xFFFFFFFF


def _check_ranges(packet: Packet) -> None:
    if packet.outcome not in _OUTCOMES or packet.mode not in _MODES:
        message = "mode or outcome is not in the vocabulary"
        raise ValueError(message)
    if packet.grid_fine.size and int(np.max(packet.grid_fine)) > _MATERIAL_MAX:
        message = "grid_fine class must be 0..23"
        raise ValueError(message)
    if packet.grid_macro.size and int(np.max(packet.grid_macro[0])) > _MATERIAL_MAX:
        message = "grid_macro material must be 0..23"
        raise ValueError(message)
    if packet.grid_macro.size and int(np.max(packet.grid_macro[1])) > 1:
        message = "visited mask must be 0 or 1"
        raise ValueError(message)
    if packet.entity_type.size and int(np.max(packet.entity_type)) > _TYPE_MAX:
        message = "entity_type must be 0..255"
        raise ValueError(message)
    if packet.wand_spells.size and int(np.max(packet.wand_spells)) > _SPELL_MAX:
        message = "wand_spells must be 0..511"
        raise ValueError(message)
    if packet.biome_id < 0 or packet.biome_id > _BIOME_MAX:
        message = "biome_id must be 0..31"
        raise ValueError(message)
    if packet.item_material.size and int(np.max(packet.item_material)) > _MATERIAL_MAX:
        message = "item_material must be 0..23"
        raise ValueError(message)
