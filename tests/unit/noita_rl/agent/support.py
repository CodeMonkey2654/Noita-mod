# Copyright 2026 the Noita RL contributors.
"""Shared builders for the agent unit tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from gymnasium import spaces
from torch import Tensor

from noita_rl.agent.act_request import ActRequest
from noita_rl.agent.observation import Observation
from noita_rl.agent.transition import Transition
from noita_rl.environment.action import NVEC
from noita_rl.environment.observation_encoder import ObservationEncoder
from noita_rl.settings import AgentSettings

if TYPE_CHECKING:
    from collections.abc import Mapping

_BATCH = 1
_COMBAT = 7
_WORKSHOP = 11
_PRIVILEGED = 4
_HIDDEN = 4
_AUX = 3
_HEADS = ("move", "vertical", "aim_angle", "aim_radius", "fire", "alt", "wand")


def check(condition: object, detail: str) -> None:
    """
    Raise when a condition fails.

    Args:
        condition: Expected to be true.
        detail: Failure text.

    """
    if not condition:
        raise AssertionError(detail)


def same(left: object, right: object) -> None:
    """
    Raise when two values differ.

    Args:
        left: Actual value.
        right: Expected value.

    """
    if left != right:
        message = f"{left!r} != {right!r}"
        raise AssertionError(message)


def tensor_equal(left: Tensor, right: Tensor) -> None:
    """
    Raise unless two tensors match exactly.

    Args:
        left: Actual tensor.
        right: Expected tensor.

    """
    if tuple(left.shape) != tuple(right.shape) or not torch.equal(left, right):
        message = f"{left} != {right}"
        raise AssertionError(message)


def actor_space() -> spaces.Dict:
    """
    Return the environment's actor observation space.

    Returns:
        The Dict space published by the observation encoder.

    """
    return ObservationEncoder().observation_space


def tiny_space() -> spaces.Dict:
    """
    Return a short Dict with the same dtypes and vocabularies.

    Returns:
        A Dict whose grids and entity rows are small enough for unit tests.

    """
    return spaces.Dict(
        {
            "grid_fine": spaces.Box(0, 23, (8, 8), dtype=np.uint8),
            "grid_macro": spaces.Box(0, 23, (2, 8, 8), dtype=np.uint8),
            "entities": spaces.Box(-10, 10, (4, 24), dtype=np.float32),
            "entity_type": spaces.Box(0, 255, (4,), dtype=np.int64),
            "entity_mask": spaces.Box(0, 1, (4,), dtype=np.uint8),
            "entity_grid_pos": spaces.Box(-1, 1, (4, 2), dtype=np.float32),
            "wand_stats": spaces.Box(-10, 10, (4, 16), dtype=np.float32),
            "wand_spells": spaces.Box(0, 511, (4, 8), dtype=np.int64),
            "wand_spell_charges": spaces.Box(-1, 10, (4, 8), dtype=np.float32),
            "items": spaces.Box(-10, 10, (4, 12), dtype=np.float32),
            "item_material": spaces.Box(0, 23, (4,), dtype=np.int64),
            "player": spaces.Box(-10, 10, (64,), dtype=np.float32),
            "biome_id": spaces.Box(0, 31, (), dtype=np.int64),
            "workshop_spells": spaces.Box(-10, 10, (4, 12), dtype=np.float32),
            "workshop_spell_ids": spaces.Box(0, 511, (4,), dtype=np.int64),
            "workshop_perks": spaces.Box(-10, 10, (3, 8), dtype=np.float32),
            "workshop_perk_ids": spaces.Box(0, 1023, (3,), dtype=np.int64),
            "owned_perks": spaces.Box(0, 1, (64,), dtype=np.uint8),
        },
    )


def agent_settings() -> AgentSettings:
    """
    Build the small CPU settings slice used by unit tests.

    Returns:
        Settings with a short rollout and an 11-wide workshop head.

    """
    return AgentSettings(
        learning_rate=1e-3,
        rollout_steps=4,
        sequence_length=4,
        ppo_epochs=1,
        gamma_combat=0.5,
        gamma_workshop=0.25,
        gae_lambda=0.5,
        device="cpu",
        aim_conditioning=True,
        auxiliary=True,
        privileged_dim=64,
        workshop_actions=_WORKSHOP,
    )


def gae_settings(
    rollout_steps: int,
    sequence_length: int,
    gamma_combat: float,
    gamma_workshop: float,
    gae_lambda: float,
) -> AgentSettings:
    """
    Build settings for one GAE reference.

    Args:
        rollout_steps: Vector steps stored before an update.
        sequence_length: BPTT chunk length.
        gamma_combat: Combat discount.
        gamma_workshop: Workshop discount.
        gae_lambda: GAE lambda.

    Returns:
        CPU settings with the auxiliary readout off.

    """
    return AgentSettings(
        rollout_steps=rollout_steps,
        sequence_length=sequence_length,
        gamma_combat=gamma_combat,
        gamma_workshop=gamma_workshop,
        gae_lambda=gae_lambda,
        device="cpu",
        auxiliary=False,
        workshop_actions=_WORKSHOP,
    )


def blank(space: spaces.Dict, batch: int = _BATCH) -> Observation:
    """
    Return a zero observation with a leading batch axis.

    Args:
        space: Dict space that names every leaf.
        batch: Batch size.

    Returns:
        A batched observation of zeros.

    """
    arrays: dict[str, np.ndarray] = {}
    for key, leaf in space.spaces.items():
        if not isinstance(leaf, spaces.Box):
            message = f"{key} must be a Box"
            raise TypeError(message)
        arrays[key] = np.zeros((batch, *leaf.shape), dtype=leaf.dtype)
    return Observation.from_arrays(arrays, space, torch.device("cpu"))


def column(*values: float) -> Tensor:
    """
    Return a float column vector.

    Args:
        values: One scalar per row.

    Returns:
        Float tensor of shape ``[len(values)]``.

    """
    return torch.tensor(values, dtype=torch.float32)


def request(observation: Observation, hidden: Tensor, privileged: Tensor) -> ActRequest:
    """
    Build an actor-critic request with every index legal.

    Args:
        observation: Batched observation.
        hidden: GRU state ``[B, hidden]``.
        privileged: Critic-only state ``[B, privileged]``.

    Returns:
        A deterministic combat request.

    """
    batch = int(observation.player.shape[0])
    masks = {name: _mask(batch, width, off=False) for name, width in zip(_HEADS, NVEC, strict=True)}
    masks["workshop"] = _mask(batch, _WORKSHOP, off=False)
    return ActRequest(
        observation=observation,
        hidden=hidden,
        done=torch.zeros(batch),
        privileged=privileged,
        mode=torch.zeros(batch, dtype=torch.long),
        deterministic=True,
        move_mask=masks["move"],
        vertical_mask=masks["vertical"],
        aim_angle_mask=masks["aim_angle"],
        aim_radius_mask=masks["aim_radius"],
        fire_mask=masks["fire"],
        alt_mask=masks["alt"],
        wand_mask=masks["wand"],
        workshop_mask=masks["workshop"],
    )


def transition(
    observation: Observation,
    reward: Tensor,
    value: Tensor,
    mode: Tensor,
    marks: tuple[Tensor, Tensor, Tensor, Tensor],
) -> Transition:
    """
    Store one synthetic vector step for GAE.

    Args:
        observation: Observation at the decision.
        reward: Reward ``[B]``.
        value: Critic value ``[B]``.
        mode: Zero for combat and one for workshop.
        marks: ``(valid, terminal, timeout, timeout_value)``.

    Returns:
        A transition whose unused fields are zeros.

    """
    valid, terminal, timeout, timeout_value = marks
    batch = int(reward.shape[0])
    zeros = torch.zeros(batch)
    return Transition(
        observation=observation,
        combat=torch.zeros(batch, _COMBAT, dtype=torch.long),
        workshop=torch.zeros(batch, dtype=torch.long),
        log_prob=zeros,
        value=value,
        hidden=torch.zeros(batch, _HIDDEN),
        done=torch.zeros(batch),
        reward=reward,
        mode=mode,
        privileged=torch.zeros(batch, _PRIVILEGED),
        valid=valid,
        terminal=terminal,
        timeout=timeout,
        timeout_value=timeout_value,
        aux_target=torch.zeros(batch, _AUX),
        move_mask=_mask(batch, NVEC[0], off=False),
        vertical_mask=_mask(batch, NVEC[1], off=False),
        aim_angle_mask=_mask(batch, NVEC[2], off=False),
        aim_radius_mask=_mask(batch, NVEC[3], off=False),
        fire_mask=_mask(batch, NVEC[4], off=False),
        alt_mask=_mask(batch, NVEC[5], off=False),
        wand_mask=_mask(batch, NVEC[6], off=False),
        workshop_mask=_mask(batch, _WORKSHOP, off=False),
    )


def flags(batch: int, *, on: bool) -> Tensor:
    """
    Return a boolean vector that is either all true or all false.

    Args:
        batch: Vector width.
        on: Stored bit.

    Returns:
        A bool tensor of shape ``[batch]``.

    """
    if on:
        return torch.ones(batch, dtype=torch.bool)
    return torch.zeros(batch, dtype=torch.bool)


def combat_mode(batch: int) -> Tensor:
    """
    Return a combat mode vector.

    Args:
        batch: Vector width.

    Returns:
        Zeros of dtype long.

    """
    return torch.zeros(batch, dtype=torch.long)


def workshop_mode(batch: int) -> Tensor:
    """
    Return a workshop mode vector.

    Args:
        batch: Vector width.

    Returns:
        Ones of dtype long.

    """
    return torch.ones(batch, dtype=torch.long)


def mask_mapping(mask: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Copy a mask mapping.

    Args:
        mask: Head name to boolean array.

    Returns:
        A plain dict.

    """
    return {key: np.asarray(value) for key, value in mask.items()}


def _mask(batch: int, width: int, *, off: bool) -> Tensor:
    if off:
        mask = torch.zeros(batch, width, dtype=torch.bool)
        mask[:, 0] = True
        return mask
    return torch.ones(batch, width, dtype=torch.bool)
