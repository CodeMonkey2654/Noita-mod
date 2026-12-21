# Copyright 2026 the Noita RL contributors.
"""Scripted oracle for combat movement and Holy Mountain perks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from noita_rl.agent.action_mask import ActionMask, read_action_mask
from noita_rl.agent.agent import Agent
from noita_rl.agent.observation import FIRE_STAIN, GOAL_UX, GOAL_UY, HAS_GOAL
from noita_rl.agent.workshop_policy_head import DONE

_NEGATIVE = 1

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from noita_rl.settings import AgentSettings

_MIN_STEPS = 0
_IDLE = 0
_POSITIVE = 2
_AIM_BINS = 24
_AIM_MID = 1
_FIRE_ON = 1
_WATER = 3
_THREAT = 0.05
_GOAL = 0.15
_DX = 0
_DY = 1
_HIT = 12
_ENEMY = 20
_PROJECTILE = 21
_ENTITY_FEATURES = 24
_PERK_SLOTS = 3
_PICK_OFFSET = 1
_COMBAT_WIDTH = 7
_AIM_RADIUS_INDEX = 3
_FIRE_INDEX = 4
_ALT_INDEX = 5
_WAND_INDEX = 6
_MATRIX = 2
_MARKER = "scripted\n"


class ScriptedAgent(Agent):
    """Walk toward the goal, fire at the hottest threat, and pick a perk."""

    def __init__(self, settings: AgentSettings) -> None:
        """
        Store the workshop width.

        Args:
            settings: Supplies ``workshop_actions``.

        """
        self._workshop_actions = settings.workshop_actions

    def learn(self, total_steps: int) -> None:
        """
        Ignore training. The oracle does not update.

        Args:
            total_steps: Unused step budget. Negative values are rejected.

        Raises:
            ValueError: ``total_steps`` is negative.

        """
        if total_steps < _MIN_STEPS:
            message = "total_steps must be non-negative"
            raise ValueError(message)

    def predict(
        self,
        observation: Mapping[str, npt.NDArray[np.generic]],
        mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
        *,
        deterministic: bool = False,
        action_mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
    ) -> tuple[Mapping[str, npt.NDArray[np.int64]], npt.NDArray[np.float32]]:
        """
        Return the oracle action. The oracle does not explore.

        Args:
            observation: Single-environment observation.
            mask: Positional legality mask.
            deterministic: Accepted so evaluation can pass the keyword.
            action_mask: Keyword legality mask. Wins over ``mask``.

        Returns:
            The action mapping and an empty hidden state.

        """
        self._deterministic = deterministic
        legal = read_action_mask(
            action_mask if action_mask is not None else mask,
            workshop_actions=self._workshop_actions,
        )
        combat = _combat(observation, legal)
        workshop = np.array(_workshop(observation, legal), dtype=np.int64)
        hidden = np.zeros(0, dtype=np.float32)
        return {"combat": combat, "workshop": workshop}, hidden

    def save(self, path: Path) -> None:
        """
        Write a marker. The oracle has no weights.

        Args:
            path: Destination text file.

        """
        path.write_text(_MARKER, encoding="utf-8")

    def load(self, path: Path) -> None:
        """
        Accept a marker written by ``save``.

        Args:
            path: File written by ``save``.

        Raises:
            ValueError: The file is not an oracle checkpoint.

        """
        if path.read_text(encoding="utf-8") != _MARKER:
            message = "not a scripted checkpoint"
            raise ValueError(message)


def _combat(
    observation: Mapping[str, npt.NDArray[np.generic]],
    legal: ActionMask,
) -> npt.NDArray[np.int64]:
    player = np.asarray(observation["player"], dtype=np.float32).reshape(-1)
    action = np.zeros(_COMBAT_WIDTH, dtype=np.int64)
    action[0] = _axis(player, GOAL_UX, legal.move, has_goal=_flag(player, HAS_GOAL))
    action[1] = _axis(player, GOAL_UY, legal.vertical, has_goal=_flag(player, HAS_GOAL))
    aim, fire = _aim(observation, legal)
    action[_MATRIX] = aim
    action[_AIM_RADIUS_INDEX] = _choose(_AIM_MID if fire == _FIRE_ON else _IDLE, legal.aim_radius)
    action[_FIRE_INDEX] = _choose(fire, legal.fire)
    action[_ALT_INDEX] = _choose(_WATER if _burning(player) else _IDLE, legal.alt)
    action[_WAND_INDEX] = _choose(_IDLE, legal.wand)
    return action


def _axis(
    player: npt.NDArray[np.float32],
    index: int,
    mask: npt.NDArray[np.bool_],
    *,
    has_goal: bool,
) -> int:
    if not has_goal or index >= int(player.shape[0]):
        return _choose(_IDLE, mask)
    value = float(player[index])
    if value > _GOAL:
        return _choose(_POSITIVE, mask)
    if value < -_GOAL:
        return _choose(_NEGATIVE, mask)
    return _choose(_IDLE, mask)


def _aim(
    observation: Mapping[str, npt.NDArray[np.generic]],
    legal: ActionMask,
) -> tuple[int, int]:
    rows = _entities(observation)
    valid = np.asarray(observation["entity_mask"], dtype=np.int64).reshape(-1) > 0
    best: int | None = None
    threat = _THREAT
    for index in range(rows.shape[0]):
        if index >= valid.shape[0] or not bool(valid[index]):
            continue
        family = float(rows[index, _ENEMY]) + float(rows[index, _PROJECTILE])
        score = float(rows[index, _HIT])
        if family <= 0.0 or score < threat:
            continue
        best = index
        threat = score
    if best is None:
        return _choose(_IDLE, legal.aim_angle), _IDLE
    angle = math.atan2(float(rows[best, _DY]), float(rows[best, _DX]))
    if angle < 0.0:
        angle += math.tau
    bucket = int(angle / math.tau * _AIM_BINS) % _AIM_BINS
    return _choose(bucket, legal.aim_angle), _FIRE_ON


def _workshop(observation: Mapping[str, npt.NDArray[np.generic]], legal: ActionMask) -> int:
    perks = _perks(observation)
    for row in range(_PERK_SLOTS):
        choice = row + _PICK_OFFSET
        if choice >= int(legal.workshop.shape[0]):
            break
        if (
            perks is not None
            and float(np.abs(perks[row]).sum()) > 0.0
            and bool(legal.workshop[choice])
        ):
            return choice
    return _choose(DONE, legal.workshop)


def _entities(observation: Mapping[str, npt.NDArray[np.generic]]) -> npt.NDArray[np.float32]:
    array = np.asarray(observation["entities"], dtype=np.float32)
    if array.ndim == _MATRIX:
        return array
    if array.ndim == _PERK_SLOTS and array.shape[-1] == _ENTITY_FEATURES:
        return np.asarray(array[0], dtype=np.float32)
    message = "entities must be [N, 24]"
    raise ValueError(message)


def _perks(observation: Mapping[str, npt.NDArray[np.generic]]) -> npt.NDArray[np.float32] | None:
    raw = observation.get("workshop_perks")
    if not isinstance(raw, np.ndarray):
        return None
    array = np.asarray(raw, dtype=np.float32)
    if array.ndim == _MATRIX:
        return array
    if array.ndim == _PERK_SLOTS:
        return np.asarray(array[0], dtype=np.float32)
    return None


def _choose(preferred: int, mask: npt.NDArray[np.bool_]) -> int:
    if 0 <= preferred < int(mask.shape[0]) and bool(mask[preferred]):
        return preferred
    return int(np.flatnonzero(mask)[0])


def _flag(player: npt.NDArray[np.float32], index: int) -> bool:
    if index >= int(player.shape[0]):
        return False
    return float(player[index]) > 0.0


def _burning(player: npt.NDArray[np.float32]) -> bool:
    return _flag(player, FIRE_STAIN)
