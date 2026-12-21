# Copyright 2026 the Noita RL contributors.
"""
Telemetry strip shared with mod/files/agent/agent.lua.

FileChannel frames the packet with NRCH and a little-endian seq. The same bytes can still
be drawn as a colour strip (three bytes per cell). Quantised fields stay inside 2048 bytes.
The 36-float player vector is the observation authority:

kinematics 6, vitals 5, status 8, wand 7, goal 10.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from enum import IntEnum

import gymnasium as gym
import numpy as np

_N7 = 2
_N6 = 3
_N5 = 2
_N4 = 1e-6
_N3 = 1e-3
_N2 = 1e-3
_N1 = 1e-3

AGENT_VERSION = 4
AGENT_COLS = 128
GRID_SIZE = 32
ENTITY_SLOTS = 32
ENTITY_BYTES = 8
RAYS = 16
RAY_COUNT = 32
RAY_RANGE = 256.0
PLAYER_DIM = 36
LOADOUT_ROWS, LOADOUT_COLS = 4, 16

BUTTONS = (
    "left",
    "right",
    "up",
    "down",
    "jump",
    "fire",
    "kick",
    "interact",
    "aim_left",
    "aim_right",
    "aim_up",
    "aim_down",
)
LOCATOR = (78, 82, AGENT_VERSION)
COMBAT_ACTION_SPACE = gym.spaces.MultiDiscrete([3, 3, 24, 3, 2, 5, 5])
AIM_RADII = (32.0, 96.0, 192.0)

_PACKET = struct.Struct("<3sHIIBBBHBBBIIiiB7BBBHI4h1024s32sI256s72s64sI")
PACKET_BYTES = _PACKET.size


def checksum(payload: bytes) -> int:
    """XOR of little-endian 4-byte words, zero padded (A.checksum in agent.lua)."""
    value = 0
    for offset in range(0, len(payload), 4):
        value ^= int.from_bytes(payload[offset : offset + 4].ljust(4, b"\x00"), "little")
    return value & 0xFFFFFFFF


class Objective(IntEnum):
    """Objective."""

    REACH_GOAL = 1
    KILL_ALL = 2
    COLLECT_GOLD = 3
    SURVIVE = 4


class Reason(IntEnum):
    """Reason."""

    NONE = 0
    SUCCESS = 1
    DIED = 2
    LEFT_ROOM = 3
    TIMEOUT = 4


@dataclass(slots=True)
class Target:
    """Target."""

    dx: float
    dy: float
    hp: float = 0.0


@dataclass(slots=True)
class AgentPacket:
    """AgentPacket."""

    frame: int
    episode: int
    cmd_seq: int
    room_index: int
    room_count: int
    attempt: int
    objective: Objective
    terminal: bool
    reason: Reason
    steps: int
    max_steps: int
    reward: float
    episode_return: float
    frame_delta: int = 4
    echo_move: int = 0
    echo_vert: int = 0
    echo_aim_bin: int = 0
    echo_aim_r: int = 0
    echo_fire: int = 0
    echo_alt: int = 0
    echo_wand: int = 0
    in_workshop: bool = False
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    hp: float = 4.0
    max_hp: float = 4.0
    gold: int = 0
    on_ground: bool = False
    has_goal: bool = False
    in_goal: bool = False
    overlay: bool = False
    buttons: frozenset[str] = field(default_factory=frozenset)
    aim_x: float = 1.0
    aim_y: float = 0.0
    mana: int = 0
    mana_max: int = 0
    goal_dx: float = 0.0
    goal_dy: float = 0.0
    goal_dist: float = 0.0
    enemies_alive: int = 0
    gold_left: int = 0
    enemies: list[Target] = field(default_factory=list)
    golds: list[Target] = field(default_factory=list)
    rays: list[float] = field(default_factory=list)
    liquid_rays: list[float] = field(default_factory=list)
    grid: np.ndarray = field(
        default_factory=lambda: np.zeros(GRID_SIZE * GRID_SIZE, np.uint8), repr=False
    )
    rays_raw: np.ndarray = field(
        default_factory=lambda: np.full(RAY_COUNT, 255, np.uint8), repr=False
    )
    entity_mask_bits: int = 0
    entity_wire: bytes = field(
        default_factory=lambda: bytes(ENTITY_SLOTS * ENTITY_BYTES), repr=False
    )
    player_raw: np.ndarray = field(
        default_factory=lambda: np.zeros(PLAYER_DIM, np.int16), repr=False
    )
    loadout_raw: np.ndarray = field(
        default_factory=lambda: np.full(LOADOUT_ROWS * LOADOUT_COLS, 128, np.uint8),
        repr=False,
    )


def observation_space() -> gym.spaces.Dict:
    """Observation space."""
    return gym.spaces.Dict(
        {
            "grid": gym.spaces.Box(0, 7, shape=(1, GRID_SIZE, GRID_SIZE), dtype=np.uint8),
            "rays": gym.spaces.Box(0.0, 1.0, shape=(RAY_COUNT,), dtype=np.float32),
            "entities": gym.spaces.Box(-10.0, 10.0, shape=(ENTITY_SLOTS, 16), dtype=np.float32),
            "entity_type": gym.spaces.Box(0, 63, shape=(ENTITY_SLOTS,), dtype=np.int64),
            "entity_mask": gym.spaces.Box(0, 1, shape=(ENTITY_SLOTS,), dtype=np.uint8),
            "player": gym.spaces.Box(-10.0, 10.0, shape=(PLAYER_DIM,), dtype=np.float32),
            "loadout": gym.spaces.Box(
                -10.0, 10.0, shape=(LOADOUT_ROWS, LOADOUT_COLS), dtype=np.float32
            ),
        }
    )


def _player_from_raw(raw: np.ndarray) -> np.ndarray:
    """Player from raw."""
    return (raw.astype(np.float32) / 1000.0).clip(-10.0, 10.0)


def _loadout_from_raw(raw: np.ndarray) -> np.ndarray:
    """Loadout from raw."""
    values = (raw.astype(np.float32) - 128.0) / 127.0
    return values.reshape(LOADOUT_ROWS, LOADOUT_COLS)


def pack_player_vec(values: np.ndarray) -> bytes:
    """Pack player vec."""
    clipped = np.clip(np.asarray(values, dtype=np.float32), -10.0, 10.0)
    return np.round(clipped * 1000).astype(np.int16).tobytes()


def pack_loadout_vec(values: np.ndarray) -> bytes:
    """Pack loadout vec."""
    flat = np.clip(np.asarray(values, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return np.round(flat * 127.0 + 128.0).astype(np.uint8).tobytes()


def _decode_entities(
    entity_wire: bytes, mask_bits: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode entities."""
    entities = np.zeros((ENTITY_SLOTS, 16), dtype=np.float32)
    types = np.zeros(ENTITY_SLOTS, dtype=np.int64)
    mask = np.zeros(ENTITY_SLOTS, dtype=np.uint8)
    for slot in range(ENTITY_SLOTS):
        if (mask_bits >> slot) & 1 == 0 or len(entity_wire) < (slot + 1) * ENTITY_BYTES:
            continue
        off = slot * ENTITY_BYTES
        dx = struct.unpack_from("<h", entity_wire, off)[0] / 10.0
        dy = struct.unpack_from("<h", entity_wire, off + 2)[0] / 10.0
        dvx = struct.unpack_from("<b", entity_wire, off + 4)[0] * 2.0
        dvy = struct.unpack_from("<b", entity_wire, off + 5)[0] * 2.0
        hp_frac = entity_wire[off + 6] / 255.0
        packed = entity_wire[off + 7]
        family = packed >> 6
        dist = math.hypot(dx, dy)
        ux = dx / dist if dist > _N1 else 0.0
        uy = dy / dist if dist > _N2 else 0.0
        closing = 0.0
        if dist > _N3:
            closing = float(np.clip(-(dx * dvx + dy * dvy) / (dist * 200.0), -2.0, 2.0))
        speed2 = dvx * dvx + dvy * dvy
        t_cpa, miss = 0.0, dist
        if speed2 > _N4:
            t_cpa = max(0.0, -(dx * dvx + dy * dvy) / speed2)
            miss = math.hypot(dx + dvx * t_cpa, dy + dvy * t_cpa)
        hit = math.exp(-miss / 16.0) if 0.0 < t_cpa < 1.0 else 0.0
        entities[slot, 0:8] = (
            np.clip(dx / 256.0, -2, 2),
            np.clip(dy / 256.0, -2, 2),
            ux,
            uy,
            math.log1p(dist) / math.log1p(256.0),
            np.clip(dvx / 200.0, -2, 2),
            np.clip(dvy / 200.0, -2, 2),
            hp_frac,
        )
        entities[slot, 9] = 1.0
        entities[slot, 10] = closing
        entities[slot, 11] = hit
        entities[slot, 12] = float(np.clip(t_cpa, 0.0, 1.0))
        entities[slot, 13] = float(family == 1)
        entities[slot, 14] = float(family == _N5)
        entities[slot, 15] = float(family == _N6)
        types[slot] = packed & 63
        mask[slot] = 1
    return entities, types, mask


def observation_dict(packet: AgentPacket) -> dict[str, np.ndarray]:
    """Observation dict."""
    player = _player_from_raw(packet.player_raw)
    if player.shape[0] != PLAYER_DIM:
        player = np.resize(player, PLAYER_DIM)
    entities, entity_type, entity_mask = _decode_entities(
        packet.entity_wire, packet.entity_mask_bits
    )
    return {
        "grid": np.clip(packet.grid, 0, 7).astype(np.uint8).reshape(1, GRID_SIZE, GRID_SIZE),
        "rays": packet.rays_raw.astype(np.float32) / 255.0,
        "entities": entities,
        "entity_type": entity_type,
        "entity_mask": entity_mask,
        "player": player.astype(np.float32),
        "loadout": _loadout_from_raw(packet.loadout_raw).astype(np.float32),
    }


def _ray_pixels(byte_val: int) -> float:
    """Ray pixels."""
    return byte_val / 255.0 * RAY_RANGE


def parse_packet(data: bytes) -> AgentPacket:
    """Parse packet."""
    if len(data) < PACKET_BYTES:
        msg = f"Agent packet too short: {len(data)} < {PACKET_BYTES}"
        raise ValueError(msg)
    if tuple(data[:3]) != LOCATOR:
        msg = "Not an agent packet (bad magic or version)"
        raise ValueError(msg)
    length = int.from_bytes(data[3:5], "little")
    if length != PACKET_BYTES - 4:
        msg = f"Agent packet length {length} != {PACKET_BYTES - 4}: mod and Python out of sync"
        raise ValueError(msg)
    if checksum(data[:length]) != struct.unpack_from("<I", data, length)[0]:
        msg = "Agent packet checksum mismatch"
        raise ValueError(msg)
    (
        _magic,
        _length,
        frame,
        episode,
        cmd_seq,
        room_index,
        room_count,
        attempt,
        objective,
        terminal,
        reason,
        steps,
        max_steps,
        reward,
        ret,
        frame_delta,
        echo_move,
        echo_vert,
        echo_aim_bin,
        echo_aim_r,
        echo_fire,
        echo_alt,
        echo_wand,
        in_workshop,
        flags,
        buttons,
        gold,
        x,
        y,
        vx,
        vy,
        grid_b,
        rays_b,
        mask_bits,
        entity_b,
        player_b,
        loadout_b,
        _checksum,
    ) = _PACKET.unpack(data[:PACKET_BYTES])
    player = np.frombuffer(player_b, dtype="<i2").copy()
    player_f = _player_from_raw(player)
    max_hp = float(np.expm1(player_f[7] * 5.0))
    hp = float(player_f[6] * max(max_hp, 0.01))
    dist = float(np.expm1(max(float(player_f[29]), 0.0) * 6.0))
    rays_raw = np.frombuffer(rays_b, dtype=np.uint8).copy()
    return AgentPacket(
        frame=frame,
        episode=episode,
        cmd_seq=cmd_seq,
        room_index=room_index,
        room_count=room_count,
        attempt=attempt,
        objective=Objective(objective),
        terminal=bool(terminal),
        reason=Reason(reason),
        steps=steps,
        max_steps=max_steps,
        reward=reward / 1000.0,
        episode_return=ret / 1000.0,
        frame_delta=frame_delta,
        echo_move=echo_move,
        echo_vert=echo_vert,
        echo_aim_bin=echo_aim_bin,
        echo_aim_r=echo_aim_r,
        echo_fire=echo_fire,
        echo_alt=echo_alt,
        echo_wand=echo_wand,
        in_workshop=bool(in_workshop),
        x=x / 10.0,
        y=y / 10.0,
        vx=vx / 10.0,
        vy=vy / 10.0,
        hp=hp,
        max_hp=max_hp,
        gold=gold,
        on_ground=bool(flags & 1),
        has_goal=bool(flags & 2),
        in_goal=bool(flags & 4),
        overlay=bool(flags & 8),
        buttons=frozenset(name for bit, name in enumerate(BUTTONS) if buttons >> bit & 1),
        aim_x=float(player_f[3]),
        aim_y=float(player_f[4]),
        goal_dx=float(player_f[27] * dist),
        goal_dy=float(player_f[28] * dist),
        goal_dist=dist,
        grid=np.frombuffer(grid_b, dtype=np.uint8).copy(),
        rays_raw=rays_raw,
        entity_mask_bits=mask_bits,
        entity_wire=bytes(entity_b),
        player_raw=player,
        loadout_raw=np.frombuffer(loadout_b, dtype=np.uint8).copy(),
        rays=[_ray_pixels(int(b)) for b in rays_raw[:RAYS]],
        liquid_rays=[_ray_pixels(int(b)) for b in rays_raw[RAYS:RAY_COUNT]],
    )


def clamp_combat_action(
    action: np.ndarray,
    *,
    allow_combat: bool = False,
    allow_water: bool = False,
) -> np.ndarray:
    """Stage-1 rooms keep unused combat heads at neutral."""
    out = np.asarray(action, dtype=np.int64).reshape(-1).copy()
    if out.shape != (7,):
        msg = f"Action {action!r} is outside {COMBAT_ACTION_SPACE}"
        raise ValueError(msg)
    if not allow_combat:
        out[2] = 0
        out[3] = 0
        out[4] = 0
        out[6] = 0
        out[5] = 3 if allow_water else 0
    return out


def combat_action_neutral() -> np.ndarray:
    """Combat action neutral."""
    return np.zeros(7, dtype=np.int64)


def _locate(pixels: np.ndarray, search: int = 480) -> tuple[int, int, int, int] | None:
    """Locate."""
    region = pixels[:search, :search, :3].astype(np.int16)
    mask = (np.abs(region - np.array(LOCATOR, dtype=np.int16)) <= _N7).all(axis=2)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    y0 = int(ys.min())
    x0 = int(xs[ys == y0].min())
    run_x = 0
    while x0 + run_x < mask.shape[1] and mask[y0, x0 + run_x]:
        run_x += 1
    run_y = 0
    while y0 + run_y < mask.shape[0] and mask[y0 + run_y, x0]:
        run_y += 1
    return x0, y0, run_x, run_y


def _read(pixels: np.ndarray, x0: float, y0: float, pitch: float, cells: int) -> bytes:
    """Read."""
    index = np.arange(cells)
    cols, rows = index % AGENT_COLS, index // AGENT_COLS
    xs = np.floor(x0 + (cols + 0.5) * pitch).astype(int)
    ys = np.floor(y0 + (rows + 0.5) * pitch).astype(int)
    if xs.max() >= pixels.shape[1] or ys.max() >= pixels.shape[0]:
        msg = "Strip runs off the captured image"
        raise ValueError(msg)
    return pixels[ys, xs, :3].astype(np.uint8).tobytes()


def decode_agent_strip(
    pixels: np.ndarray,
    hint: tuple[float, float, float] | None = None,
) -> tuple[AgentPacket, tuple[float, float, float]]:
    """Decode agent strip."""
    cells = -(-PACKET_BYTES // 3)
    if hint is not None:
        try:
            return parse_packet(_read(pixels, *hint, cells)), hint
        except ValueError:
            pass
    found = _locate(pixels)
    if found is None:
        msg = "Telemetry strip not found: is Noita in RL agent mode and fully visible?"
        raise ValueError(msg)
    x0, y0, run_x, run_y = found
    run = max(run_x, run_y)
    errors: list[str] = []
    for pitch in np.arange(max(1.0, run - 0.75), run + 2.0, 0.05):
        for shift in (0.0, -0.5, 0.5):
            guess = (x0 + shift, y0 + shift, float(pitch))
            try:
                return parse_packet(_read(pixels, *guess, cells)), guess
            except ValueError as error:
                errors.append(str(error))
    msg = f"Telemetry strip found at {x0},{y0} but did not decode ({errors[-1]})"
    raise ValueError(msg)
