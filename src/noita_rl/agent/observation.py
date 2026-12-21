# Copyright 2026 the Noita RL contributors.
"""Batched actor observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from noita_rl.agent.schema import box_shape, require_dict
from noita_rl.environment.observation_encoder import P_GOAL, P_HP, P_SLOT, P_STAIN

if TYPE_CHECKING:
    from collections.abc import Mapping

    from gymnasium import spaces

# Indexes shared with the observation encoder. There is no absolute x or y.
HP_INDEX = P_HP
WAND_ONEHOT_START = P_SLOT
WAND_ONEHOT_COUNT = 4
FIRE_STAIN = P_STAIN
HAZARD_INDICES = (P_STAIN, P_STAIN + 2, P_STAIN + 3, P_STAIN + 4, P_STAIN + 14, P_STAIN + 15)
HAS_GOAL = P_GOAL
GOAL_UX = P_GOAL + 1
GOAL_UY = P_GOAL + 2
MANA_STAT = 7
PLAYER_WIDTH = P_GOAL + 8
_BATCH = 1
_CHANNEL = 1
_MACRO_CHANNELS = 2
_TIME_AND_BATCH = 2


@dataclass(frozen=True, slots=True, kw_only=True)
class Observation:
    """Actor tensors with a leading batch (or ``T, B``) dimension."""

    grid_fine: Tensor
    grid_macro: Tensor
    entities: Tensor
    entity_type: Tensor
    entity_mask: Tensor
    entity_grid_pos: Tensor
    wand_stats: Tensor
    wand_spells: Tensor
    wand_spell_charges: Tensor
    items: Tensor
    item_material: Tensor
    player: Tensor
    biome_id: Tensor
    workshop_spells: Tensor
    workshop_spell_ids: Tensor
    workshop_perks: Tensor
    workshop_perk_ids: Tensor
    owned_perks: Tensor

    def to(self, device: torch.device) -> Observation:
        """
        Move every tensor onto ``device``.

        Args:
            device: Destination device.

        Returns:
            A new observation on that device.

        """
        return Observation(
            grid_fine=self.grid_fine.to(device),
            grid_macro=self.grid_macro.to(device),
            entities=self.entities.to(device),
            entity_type=self.entity_type.to(device),
            entity_mask=self.entity_mask.to(device),
            entity_grid_pos=self.entity_grid_pos.to(device),
            wand_stats=self.wand_stats.to(device),
            wand_spells=self.wand_spells.to(device),
            wand_spell_charges=self.wand_spell_charges.to(device),
            items=self.items.to(device),
            item_material=self.item_material.to(device),
            player=self.player.to(device),
            biome_id=self.biome_id.to(device),
            workshop_spells=self.workshop_spells.to(device),
            workshop_spell_ids=self.workshop_spell_ids.to(device),
            workshop_perks=self.workshop_perks.to(device),
            workshop_perk_ids=self.workshop_perk_ids.to(device),
            owned_perks=self.owned_perks.to(device),
        )

    def flatten_time(self) -> tuple[Observation, int, int]:
        """
        Merge leading ``[T, B]`` into one batch.

        Returns:
            Flat observation plus the original time and batch sizes.

        """
        time, batch = int(self.player.shape[0]), int(self.player.shape[1])

        def flat(tensor: Tensor) -> Tensor:
            return tensor.reshape(time * batch, *tensor.shape[_TIME_AND_BATCH:])

        return (
            Observation(
                grid_fine=flat(self.grid_fine),
                grid_macro=flat(self.grid_macro),
                entities=flat(self.entities),
                entity_type=flat(self.entity_type),
                entity_mask=flat(self.entity_mask),
                entity_grid_pos=flat(self.entity_grid_pos),
                wand_stats=flat(self.wand_stats),
                wand_spells=flat(self.wand_spells),
                wand_spell_charges=flat(self.wand_spell_charges),
                items=flat(self.items),
                item_material=flat(self.item_material),
                player=flat(self.player),
                biome_id=flat(self.biome_id),
                workshop_spells=flat(self.workshop_spells),
                workshop_spell_ids=flat(self.workshop_spell_ids),
                workshop_perks=flat(self.workshop_perks),
                workshop_perk_ids=flat(self.workshop_perk_ids),
                owned_perks=flat(self.owned_perks),
            ),
            time,
            batch,
        )

    @classmethod
    def from_arrays(
        cls,
        arrays: Mapping[str, np.ndarray],
        space: spaces.Dict,
        device: torch.device,
    ) -> Observation:
        """
        Normalize numpy observations from one step or one vector step.

        ``grid_fine`` may be ``[H, W]``, ``[1, H, W]``, ``[B, H, W]``, or
        ``[B, 1, H, W]``. Every other leaf is either unbatched or has a
        leading batch axis.

        Args:
            arrays: Observation mapping from the environment.
            space: Dict space the arrays must match.
            device: Device for the resulting tensors.

        Returns:
            A batched observation.

        """
        checked = require_dict(space)
        fine_shape = box_shape(checked, "grid_fine")
        macro_shape = box_shape(checked, "grid_macro")
        return cls(
            grid_fine=_long(device, _grid_fine(_array(arrays, "grid_fine"), fine_shape)),
            grid_macro=_long(device, _grid_macro(_array(arrays, "grid_macro"), macro_shape)),
            entities=_float(
                device,
                _batch(_array(arrays, "entities"), box_shape(checked, "entities")),
            ),
            entity_type=_long(
                device,
                _batch(_array(arrays, "entity_type"), box_shape(checked, "entity_type")),
            ),
            entity_mask=_bool(
                device,
                _batch(_array(arrays, "entity_mask"), box_shape(checked, "entity_mask")),
            ),
            entity_grid_pos=_float(
                device,
                _batch(_array(arrays, "entity_grid_pos"), box_shape(checked, "entity_grid_pos")),
            ),
            wand_stats=_float(
                device,
                _batch(_array(arrays, "wand_stats"), box_shape(checked, "wand_stats")),
            ),
            wand_spells=_long(
                device,
                _batch(_array(arrays, "wand_spells"), box_shape(checked, "wand_spells")),
            ),
            wand_spell_charges=_float(
                device,
                _batch(
                    _array(arrays, "wand_spell_charges"),
                    box_shape(checked, "wand_spell_charges"),
                ),
            ),
            items=_float(device, _batch(_array(arrays, "items"), box_shape(checked, "items"))),
            item_material=_long(
                device,
                _batch(_array(arrays, "item_material"), box_shape(checked, "item_material")),
            ),
            player=_float(device, _batch(_array(arrays, "player"), box_shape(checked, "player"))),
            biome_id=_long(
                device,
                _batch(_array(arrays, "biome_id"), box_shape(checked, "biome_id")),
            ),
            workshop_spells=_float(
                device,
                _batch(_array(arrays, "workshop_spells"), box_shape(checked, "workshop_spells")),
            ),
            workshop_spell_ids=_long(
                device,
                _batch(
                    _array(arrays, "workshop_spell_ids"),
                    box_shape(checked, "workshop_spell_ids"),
                ),
            ),
            workshop_perks=_float(
                device,
                _batch(_array(arrays, "workshop_perks"), box_shape(checked, "workshop_perks")),
            ),
            workshop_perk_ids=_long(
                device,
                _batch(
                    _array(arrays, "workshop_perk_ids"),
                    box_shape(checked, "workshop_perk_ids"),
                ),
            ),
            owned_perks=_float(
                device,
                _batch(_array(arrays, "owned_perks"), box_shape(checked, "owned_perks")),
            ),
        )


def _array(arrays: Mapping[str, np.ndarray], key: str) -> np.ndarray:
    if key not in arrays:
        message = f"observation is missing {key}"
        raise KeyError(message)
    value = arrays[key]
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, np.generic):
        return np.asarray(value)
    message = f"observation {key} must be a numpy array"
    raise TypeError(message)


def _batch(array: np.ndarray, tail: tuple[int, ...]) -> np.ndarray:
    if tail == ():
        if array.shape == ():
            return array.reshape(_BATCH)
        if array.ndim == _BATCH:
            return array
    elif array.shape == tail:
        return np.expand_dims(array, 0)
    elif array.ndim == len(tail) + _BATCH and array.shape[-len(tail) :] == tail:
        return array
    message = f"cannot batch array of shape {array.shape} into {tail}"
    raise ValueError(message)


def _grid_fine(array: np.ndarray, space_shape: tuple[int, ...]) -> np.ndarray:
    spatial = space_shape[-2:]
    if array.shape[-2:] != spatial:
        message = f"grid_fine spatial shape must be {spatial}"
        raise ValueError(message)
    if array.ndim == len(spatial):
        return array.reshape(_BATCH, *spatial)
    if array.ndim == len(spatial) + _CHANNEL and array.shape[0] == _CHANNEL:
        return array.reshape(_BATCH, *spatial)
    if array.ndim == len(spatial) + _BATCH:
        return array
    if array.ndim == len(spatial) + _MACRO_CHANNELS and array.shape[_CHANNEL] == _CHANNEL:
        return array[:, 0]
    message = f"grid_fine shape {array.shape} does not match {space_shape}"
    raise ValueError(message)


def _grid_macro(array: np.ndarray, space_shape: tuple[int, ...]) -> np.ndarray:
    tail = (_MACRO_CHANNELS, *space_shape[-_MACRO_CHANNELS:])
    if array.shape[-len(tail) :] != tail:
        message = f"grid_macro shape {array.shape} does not match {space_shape}"
        raise ValueError(message)
    if array.ndim == len(tail):
        return array.reshape(_BATCH, *tail)
    if array.ndim == len(tail) + _BATCH:
        return array
    message = f"grid_macro shape {array.shape} does not match {space_shape}"
    raise ValueError(message)


def _float(device: torch.device, array: np.ndarray) -> Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.float32), device=device)


def _long(device: torch.device, array: np.ndarray) -> Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.int64), device=device)


def _bool(device: torch.device, array: np.ndarray) -> Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.bool_), device=device)
