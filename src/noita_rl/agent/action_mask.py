# Copyright 2026 the Noita RL contributors.
"""Build and parse the environment action mask."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

from noita_rl.environment.action import NVEC
from noita_rl.environment.action_mask import ActionMask

_NEUTRAL = 0

_HEADS = ("move", "vertical", "aim_angle", "aim_radius", "fire", "alt", "wand")

__all__ = ["ActionMask", "neutral_mask", "open_mask", "read_action_mask"]


def open_mask(workshop_actions: int) -> ActionMask:
    """
    Return a mask where every combat index and workshop op is legal.

    Args:
        workshop_actions: Width of the workshop head.

    Returns:
        An all-true mask.

    """
    return ActionMask(
        move=np.ones(NVEC[0], dtype=np.bool_),
        vertical=np.ones(NVEC[1], dtype=np.bool_),
        aim_angle=np.ones(NVEC[2], dtype=np.bool_),
        aim_radius=np.ones(NVEC[3], dtype=np.bool_),
        fire=np.ones(NVEC[4], dtype=np.bool_),
        alt=np.ones(NVEC[5], dtype=np.bool_),
        wand=np.ones(NVEC[6], dtype=np.bool_),
        workshop=np.ones(workshop_actions, dtype=np.bool_),
    )


def neutral_mask(width: int) -> npt.NDArray[np.bool_]:
    """
    Mask that allows only the neutral index.

    Args:
        width: Head width.

    Returns:
        A boolean vector that is true only at index 0.

    """
    mask = np.zeros(width, dtype=np.bool_)
    mask[_NEUTRAL] = True
    return mask


def read_action_mask(payload: object, *, workshop_actions: int) -> ActionMask:
    """
    Parse an action mask mapping. Missing heads default to fully legal.

    Args:
        payload: ``ActionMask``, a mapping of boolean arrays, or none.
        workshop_actions: Workshop width used when that head is omitted.

    Returns:
        A mask whose combat heads match ``NVEC``.

    Raises:
        TypeError: The payload is not a mapping or an ``ActionMask``.
        ValueError: A head has the wrong width or no legal index.

    """
    if isinstance(payload, ActionMask):
        _validate(payload)
        return payload
    if payload is None:
        return open_mask(workshop_actions)
    if not isinstance(payload, Mapping):
        message = "action_mask must be a mapping of boolean arrays"
        raise TypeError(message)
    fallback = open_mask(workshop_actions)
    parsed = ActionMask(
        move=_head(payload, "move", fallback.move),
        vertical=_head(payload, "vertical", fallback.vertical),
        aim_angle=_head(payload, "aim_angle", fallback.aim_angle),
        aim_radius=_head(payload, "aim_radius", fallback.aim_radius),
        fire=_head(payload, "fire", fallback.fire),
        alt=_head(payload, "alt", fallback.alt),
        wand=_head(payload, "wand", fallback.wand),
        workshop=_head(payload, "workshop", fallback.workshop),
    )
    _validate(parsed)
    return parsed


def _head(
    payload: Mapping[object, object],
    name: str,
    fallback: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    raw = payload.get(name)
    if raw is None:
        return fallback
    if not isinstance(raw, np.ndarray):
        message = f"action mask {name} must be a numpy array"
        raise TypeError(message)
    return np.asarray(raw, dtype=np.bool_)


def _validate(mask: ActionMask) -> None:
    arrays = (
        mask.move,
        mask.vertical,
        mask.aim_angle,
        mask.aim_radius,
        mask.fire,
        mask.alt,
        mask.wand,
    )
    for name, array, width in zip(_HEADS, arrays, NVEC, strict=True):
        _check(name, array, width)
    _check("workshop", mask.workshop, int(mask.workshop.shape[0]))


def _check(name: str, array: npt.NDArray[np.bool_], width: int) -> None:
    if array.shape != (width,):
        message = f"action mask {name} must have shape ({width},)"
        raise ValueError(message)
    if array.dtype != np.bool_:
        message = f"action mask {name} must be bool"
        raise TypeError(message)
    if not bool(array.any()):
        message = f"action mask {name} must keep at least one legal action"
        raise ValueError(message)
