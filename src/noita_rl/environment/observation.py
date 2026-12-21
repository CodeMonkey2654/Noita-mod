# Copyright 2026 the Noita RL contributors.
"""Actor observation. Privileged state is intentionally absent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

KEYS = (
    "grid_fine",
    "grid_macro",
    "entities",
    "entity_type",
    "entity_mask",
    "entity_grid_pos",
    "wand_stats",
    "wand_spells",
    "wand_spell_charges",
    "items",
    "item_material",
    "player",
    "biome_id",
    "workshop_spells",
    "workshop_spell_ids",
    "workshop_perks",
    "workshop_perk_ids",
    "owned_perks",
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Observation:
    """Fixed-shape actor observation."""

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
    biome_id: npt.NDArray[np.int64]
    workshop_spells: npt.NDArray[np.float32]
    workshop_spell_ids: npt.NDArray[np.int64]
    workshop_perks: npt.NDArray[np.float32]
    workshop_perk_ids: npt.NDArray[np.int64]
    owned_perks: npt.NDArray[np.uint8]

    def __getitem__(self, key: str) -> npt.NDArray[np.generic]:
        """Return one observation tensor by schema name."""
        if key not in KEYS:
            raise KeyError(key)
        value = getattr(self, key)
        if not isinstance(value, np.ndarray):
            message = f"{key} is not an array"
            raise TypeError(message)
        return value

    def __iter__(self) -> Iterator[str]:
        """Yield schema keys in packet order."""
        return iter(KEYS)

    def __len__(self) -> int:
        """Return how many actor tensors this observation carries."""
        return len(KEYS)

    def tensors(self) -> dict[str, npt.NDArray[np.generic]]:
        """Return the actor tensors in schema order."""
        return {key: self[key] for key in KEYS}
