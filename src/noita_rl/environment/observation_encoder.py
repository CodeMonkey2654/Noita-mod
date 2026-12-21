# Copyright 2026 the Noita RL contributors.
"""Build the actor observation. Player indexes match Decision 01."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import gymnasium
import numpy as np
import numpy.typing as npt

from noita_rl.environment.observation import Observation

if TYPE_CHECKING:
    from noita_rl.environment.packet import Packet
    from noita_rl.environment.player_state import PlayerState

P_VX = 0
P_VY = 1
P_GROUND = 2
P_LIQUID = 3
P_AIM_X = 4
P_AIM_Y = 5
P_AIM_R = 6
P_POLY = 7
P_HP = 8
P_HP_LOG = 9
P_FLY = 10
P_AIR = 11
P_GOLD = 12
P_HURT = 13
P_DEPTH = 14
P_SLOT_WAND = 15
P_SLOT = 16
P_STAIN = 24
P_PERK = 40
P_GOAL = 56
_PLAYER = 64
_ENTITIES = 64
_SPEED = 200.0
_RANGE = 384.0
_DEPTH_SCALE = 2000.0
_GOAL_SCALE = 7.0
_HURT_CAP = 300.0
_LOG_HP = 5.0
_GOLD_SCALE = 10.0
_AIM_SCALE = 256.0
_HIT_WINDOW = 90.0
_OBS_LIMIT = 10.0
_EPS = 1e-6
_STAIN = 16
_IMMUNE = 16
_SLOTS = 8
_CLOSE = 11
_HIT = 12
_TCPA = 13


class ObservationEncoder:
    """Copy actor tensors and zero workshop fields outside workshop mode."""

    def __init__(self) -> None:
        """Build the gymnasium Dict that describes the actor observation."""
        self.observation_space = _space()

    def encode(self, packet: Packet) -> Observation:
        """Return the actor observation. Privileged state is not included."""
        entities = _entities(packet)
        workshop = packet.mode == "workshop"
        return Observation(
            grid_fine=_copy_u8(packet.grid_fine),
            grid_macro=_copy_u8(packet.grid_macro),
            entities=_bounded(entities),
            entity_type=np.array(packet.entity_type, copy=True),
            entity_mask=_copy_u8(packet.entity_mask),
            entity_grid_pos=_bounded(
                np.array(packet.entity_grid_pos, dtype=np.float32, copy=True),
                limit=1.0,
            ),
            wand_stats=_bounded(packet.wand_stats),
            wand_spells=np.array(packet.wand_spells, copy=True),
            wand_spell_charges=_bounded(packet.wand_spell_charges),
            items=_bounded(packet.items),
            item_material=np.array(packet.item_material, copy=True),
            player=_bounded(packet.player),
            biome_id=np.asarray(packet.biome_id, dtype=np.int64),
            workshop_spells=_bounded(_or_zero(packet.workshop_spells, workshop=workshop)),
            workshop_spell_ids=_or_zero_i(packet.workshop_spell_ids, workshop=workshop),
            workshop_perks=_bounded(_or_zero(packet.workshop_perks, workshop=workshop)),
            workshop_perk_ids=_or_zero_i(packet.workshop_perk_ids, workshop=workshop),
            owned_perks=_owned(packet, workshop=workshop),
        )

    def privileged(self, packet: Packet) -> npt.NDArray[np.float32]:
        """Return the critic-only vector."""
        return _bounded(packet.privileged_state)


def build_player(state: PlayerState) -> npt.NDArray[np.float32]:
    """Pack the locked 64-float player vector. There is no absolute x or y."""
    values = np.zeros(_PLAYER, dtype=np.float32)
    values[P_VX] = state.vx / _SPEED
    values[P_VY] = state.vy / _SPEED
    values[P_GROUND] = float(state.on_ground)
    values[P_LIQUID] = float(state.in_liquid)
    values[P_AIM_X] = state.aim_ux
    values[P_AIM_Y] = state.aim_uy
    values[P_AIM_R] = state.aim_radius / _AIM_SCALE
    values[P_POLY] = float(state.polymorphed)
    values[P_HP] = 0.0 if state.max_hp <= 0 else state.hp / state.max_hp
    values[P_HP_LOG] = math.log1p(max(state.max_hp, 0.0)) / _LOG_HP
    values[P_FLY] = 0.0 if state.fly_max <= 0 else state.fly / state.fly_max
    values[P_AIR] = 0.0 if state.air_max <= 0 else state.air / state.air_max
    values[P_GOLD] = math.log1p(max(state.gold, 0.0)) / _GOLD_SCALE
    hurt = min(max(state.frames_since_damage, 0.0), _HURT_CAP) / _HURT_CAP
    values[P_HURT] = hurt
    values[P_DEPTH] = float(np.clip(state.depth_px / _DEPTH_SCALE, -1.0, 5.0))
    values[P_SLOT_WAND] = float(state.slot_is_wand)
    if 0 <= state.active_slot < _SLOTS:
        values[P_SLOT + state.active_slot] = 1.0
    values[P_STAIN : P_STAIN + _STAIN] = state.stains
    values[P_PERK : P_PERK + _IMMUNE] = state.immunities
    values[P_GOAL] = float(state.has_goal)
    values[P_GOAL + 1] = state.goal_ux
    values[P_GOAL + 2] = state.goal_uy
    values[P_GOAL + 3] = math.log1p(max(state.goal_dist, 0.0)) / _GOAL_SCALE
    values[P_GOAL + 4] = float(state.in_goal)
    values[P_GOAL + 5] = state.time_remaining
    values[P_GOAL + 6] = float(state.hm_collapsed)
    values[P_GOAL + 7] = float(state.steve_spawned)
    return values


def _entities(packet: Packet) -> npt.NDArray[np.float32]:
    rows = _bounded(np.array(packet.entities, dtype=np.float32, copy=True))
    dx = rows[:, 0] * _RANGE
    dy = rows[:, 1] * _RANGE
    dvx = rows[:, 5] * _SPEED
    dvy = rows[:, 6] * _SPEED
    dist = np.hypot(dx, dy)
    closing = np.zeros(_ENTITIES, dtype=np.float32)
    near = dist > _EPS
    closing[near] = np.clip(-(dx * dvx + dy * dvy)[near] / (dist[near] * _SPEED), -2.0, 2.0)
    speed2 = dvx * dvx + dvy * dvy
    time = np.zeros(_ENTITIES, dtype=np.float32)
    moving = speed2 > _EPS
    time[moving] = -(dx * dvx + dy * dvy)[moving] / speed2[moving]
    clipped = np.clip(time, 0.0, _HIT_WINDOW)
    miss = np.hypot(dx + dvx * clipped, dy + dvy * clipped)
    hitbox = np.clip(rows[:, 7], 0.0, 2.0) * 32.0
    threat = np.exp(-miss / (hitbox + 8.0))
    threat = np.where((time > 0.0) & (time < _HIT_WINDOW), threat, 0.0)
    rows[:, _CLOSE] = closing
    rows[:, _HIT] = threat.astype(np.float32)
    rows[:, _TCPA] = np.clip(time / _HIT_WINDOW, 0.0, 1.0)
    return rows


def _space() -> gymnasium.spaces.Dict:
    u8 = np.uint8
    f32 = np.float32
    i64 = np.int64
    return gymnasium.spaces.Dict(
        {
            "grid_fine": gymnasium.spaces.Box(0, 23, (64, 64), dtype=u8),
            "grid_macro": gymnasium.spaces.Box(0, 23, (2, 32, 32), dtype=u8),
            "entities": gymnasium.spaces.Box(-10, 10, (64, 24), dtype=f32),
            "entity_type": gymnasium.spaces.Box(0, 255, (64,), dtype=i64),
            "entity_mask": gymnasium.spaces.Box(0, 1, (64,), dtype=u8),
            "entity_grid_pos": gymnasium.spaces.Box(-1, 1, (64, 2), dtype=f32),
            "wand_stats": gymnasium.spaces.Box(-10, 10, (4, 16), dtype=f32),
            "wand_spells": gymnasium.spaces.Box(0, 511, (4, 26), dtype=i64),
            "wand_spell_charges": gymnasium.spaces.Box(-1, 10, (4, 26), dtype=f32),
            "items": gymnasium.spaces.Box(-10, 10, (4, 12), dtype=f32),
            "item_material": gymnasium.spaces.Box(0, 23, (4,), dtype=i64),
            "player": gymnasium.spaces.Box(-10, 10, (64,), dtype=f32),
            "biome_id": gymnasium.spaces.Box(0, 31, (), dtype=i64),
            "workshop_spells": gymnasium.spaces.Box(-10, 10, (64, 12), dtype=f32),
            "workshop_spell_ids": gymnasium.spaces.Box(0, 511, (64,), dtype=i64),
            "workshop_perks": gymnasium.spaces.Box(-10, 10, (3, 8), dtype=f32),
            "workshop_perk_ids": gymnasium.spaces.Box(0, 1023, (3,), dtype=i64),
            "owned_perks": gymnasium.spaces.Box(0, 1, (64,), dtype=u8),
        },
    )


def _bounded(array: npt.NDArray[np.float32], limit: float = _OBS_LIMIT) -> npt.NDArray[np.float32]:
    """Replace non-finite values and keep continuous features inside the space."""
    cleaned = np.nan_to_num(
        np.asarray(array, dtype=np.float32),
        nan=0.0,
        posinf=limit,
        neginf=-limit,
    )
    return np.clip(cleaned, -limit, limit).astype(np.float32, copy=False)


def _copy_u8(array: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    return np.array(array, dtype=np.uint8, copy=True)


def _or_zero(array: npt.NDArray[np.float32], *, workshop: bool) -> npt.NDArray[np.float32]:
    if workshop:
        return np.array(array, dtype=np.float32, copy=True)
    return np.zeros(array.shape, dtype=np.float32)


def _or_zero_i(array: npt.NDArray[np.int64], *, workshop: bool) -> npt.NDArray[np.int64]:
    if workshop:
        return np.array(array, copy=True)
    return np.zeros(array.shape, dtype=np.int64)


def _owned(packet: Packet, *, workshop: bool) -> npt.NDArray[np.uint8]:
    if workshop:
        return _copy_u8(packet.owned_perks)
    return np.zeros(packet.owned_perks.shape, dtype=np.uint8)
