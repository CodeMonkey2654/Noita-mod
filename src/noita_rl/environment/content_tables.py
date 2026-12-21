# Copyright 2026 the Noita RL contributors.
"""Static entity and spell content tables. They add no packet bytes."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

_ENTITY_ROWS = 256
_ENTITY_COLS = 12
_SPELL_ROWS = 512
_SPELL_COLS = 16
_LIMIT = 10.0

# Entity columns: enemy, projectile, pickup, explosive, hp, damage, speed,
# flying, aggro, dig threat, radius, faction.
_ENEMY = (1.0, 0.0, 0.0, 0.0, 0.6, 0.4, 0.3, 0.0, 1.0, 0.0, 0.4, 1.0)
_PROJ = (0.0, 1.0, 0.0, 0.2, 0.1, 0.7, 0.8, 1.0, 0.0, 0.1, 0.2, 1.0)
_PROP = (0.0, 0.0, 0.0, 1.0, 0.3, 0.8, 0.0, 0.0, 0.0, 0.2, 0.6, 0.0)
_PICKUP = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0)

# Spell columns: projectile, modifier, multicast, static, utility, material,
# mana, cast delay, recharge, damage, explosive, friendly fire, digging, healing,
# speed, spread.
_PROJECTILE = (1, 0, 0, 0, 0, 0, 0.2, 0.15, 0.1, 0.5, 0, 0, 0, 0, 0.8, 0.1)
_MODIFIER = (0, 1, 0, 0, 0, 0, 0.15, 0.0, 0.0, 0.2, 0, 0, 0, 0, 0.2, 0)
_MULTICAST = (0, 0, 1, 0, 0, 0, 0.05, 0.0, 0.05, 0, 0, 0, 0, 0, 0, 0)
_STATIC = (0, 0, 0, 1, 0, 0, 0.3, 0.4, 0.2, 0.4, 0.3, 0.2, 0, 0, 0, 0)
_UTILITY = (0, 0, 0, 0, 1, 0, 0.25, 0.2, 0.1, 0, 0, 0, 0.4, 0.3, 0.3, 0)
_MATERIAL = (0, 0, 0, 0, 0, 1, 0.1, 0.1, 0.05, 0.1, 0, 0.3, 0.6, 0, 0.4, 0.2)


def _entities() -> npt.NDArray[np.float32]:
    table = np.zeros((_ENTITY_ROWS, _ENTITY_COLS), dtype=np.float32)
    for type_id in range(1, 32):
        table[type_id] = _ENEMY
    for type_id in range(32, 52):
        table[type_id] = _PROJ
    for type_id in range(52, 80):
        table[type_id] = _PROP
    for type_id in range(96, 112):
        table[type_id] = _PICKUP
    table[33] = (0.0, 1.0, 0.0, 1.0, 0.1, 0.9, 0.7, 1.0, 0.0, 0.2, 0.3, 1.0)
    table[96] = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0)
    table[98] = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0)
    table[101] = (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, -1.0)
    return np.clip(table, -_LIMIT, _LIMIT)


def _spells() -> npt.NDArray[np.float32]:
    table = np.zeros((_SPELL_ROWS, _SPELL_COLS), dtype=np.float32)
    classes = (_PROJECTILE, _MODIFIER, _MULTICAST, _STATIC, _UTILITY, _MATERIAL)
    for spell_id in range(1, _SPELL_ROWS):
        table[spell_id] = classes[(spell_id - 1) % len(classes)]
    # Shop spells from the mod's offer list, with distinct mana and damage.
    table[1] = (1, 0, 0, 0, 0, 0, 0.05, 0.08, 0.02, 0.3, 0, 0, 0, 0, 1.0, 0.0)
    table[5] = (1, 0, 0, 0, 0, 0, 0.1, 0.1, 0.05, 0.2, 0, 0, 1, 0, 0.6, 0.0)
    table[6] = (1, 0, 0, 0, 0, 0, 0.2, 0.2, 0.1, 0.8, 1, 0, 0, 0, 0.7, 0.1)
    table[8] = (0, 1, 0, 0, 0, 0, 0.3, 0.0, 0.0, 0.4, 0, 0, 0, 0, 0.0, 0.0)
    table[11] = (0, 0, 1, 0, 0, 0, 0.0, -0.05, 0.0, 0, 0, 0, 0, 0, 0, 0)
    table[38] = (0, 0, 0, 0, 1, 0, 0.4, 0.3, 0.2, 0, 0, 0, 0, 0.8, 0, 0)
    return np.clip(table, -_LIMIT, _LIMIT)


ENTITY_CONTENT: npt.NDArray[np.float32] = _entities()
SPELL_CONTENT: npt.NDArray[np.float32] = _spells()
ENTITY_CONTENT.setflags(write=False)
SPELL_CONTENT.setflags(write=False)
