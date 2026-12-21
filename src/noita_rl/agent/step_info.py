# Copyright 2026 the Noita RL contributors.
"""Read the step record the environment publishes as a dict."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import numpy.typing as npt

from noita_rl.agent.action_mask import read_action_mask
from noita_rl.environment.episode_summary import EpisodeSummary
from noita_rl.environment.step_info import StepInfo

ModeName = Literal["combat", "workshop"]
OutcomeName = Literal["", "death", "clear", "timeout", "desync"]

_COMBAT: ModeName = "combat"
_ONGOING: OutcomeName = ""


def read_step_info(
    payload: Mapping[str, object] | StepInfo,
    *,
    workshop_actions: int,
    privileged_dim: int,
) -> StepInfo:
    """
    Normalize one info mapping into the environment's ``StepInfo``.

    Args:
        payload: ``StepInfo`` or the dict from ``StepInfo.mapping``.
        workshop_actions: Workshop width used when the mask omits that head.
        privileged_dim: Critic vector width. A missing vector becomes zeros.

    Returns:
        A validated step record.

    Raises:
        TypeError: The payload is neither a mapping nor ``StepInfo``.

    """
    if isinstance(payload, StepInfo):
        return payload
    if not isinstance(payload, Mapping):
        message = "step info must be a mapping"
        raise TypeError(message)
    return StepInfo(
        mode=_mode(payload.get("mode", _COMBAT)),
        action_mask=read_action_mask(payload.get("action_mask"), workshop_actions=workshop_actions),
        privileged_state=_privileged(payload.get("privileged_state"), privileged_dim),
        outcome=_outcome(payload.get("outcome", _ONGOING)),
        episode=_episode(payload.get("episode")),
        frame=_whole(payload.get("frame", 0), "frame"),
        frame_delta=_whole(payload.get("frame_delta", 0), "frame_delta"),
        scenario_name=_text(payload.get("scenario_name", "")),
    )


def _mode(raw: object) -> ModeName:
    if raw == "workshop":
        return "workshop"
    if raw == "combat":
        return "combat"
    message = "mode must be combat or workshop"
    raise ValueError(message)


def _outcome(raw: object) -> OutcomeName:
    if raw == "death":
        return "death"
    if raw == "clear":
        return "clear"
    if raw == "timeout":
        return "timeout"
    if raw == "desync":
        return "desync"
    if raw == "":
        return ""
    message = "outcome must be empty, death, clear, timeout, or desync"
    raise ValueError(message)


def _privileged(raw: object, width: int) -> npt.NDArray[np.float32]:
    if raw is None:
        return np.zeros(width, dtype=np.float32)
    if not isinstance(raw, np.ndarray):
        message = "privileged_state must be a numpy array"
        raise TypeError(message)
    vector = np.asarray(raw, dtype=np.float32).reshape(-1)
    if vector.shape != (width,):
        message = f"privileged_state must have shape ({width},)"
        raise ValueError(message)
    return vector


def _episode(raw: object) -> EpisodeSummary | None:
    if raw is None:
        return None
    if isinstance(raw, EpisodeSummary):
        return raw
    if not isinstance(raw, Mapping):
        message = "episode must be a mapping or EpisodeSummary"
        raise TypeError(message)
    return EpisodeSummary(
        episode_return=_real(raw.get("episode_return"), "episode_return"),
        length=_whole(raw.get("length"), "length"),
        depth=_real(raw.get("depth"), "depth"),
        kills=_whole(raw.get("kills"), "kills"),
        desyncs=_whole(raw.get("desyncs"), "desyncs"),
        hp_frac=_real(raw.get("hp_frac"), "hp_frac"),
        gold=_whole(raw.get("gold"), "gold"),
        wand_tier=_whole(raw.get("wand_tier", 0), "wand_tier"),
        lava_fire_death=_flag(raw.get("lava_fire_death", False), "lava_fire_death"),
        hm1_reached=_flag(raw.get("hm1_reached", False), "hm1_reached"),
    )


def _real(raw: object, label: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        message = f"{label} must be a real number"
        raise TypeError(message)
    return float(raw)


def _whole(raw: object, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        message = f"{label} must be an int"
        raise TypeError(message)
    return raw


def _flag(raw: object, label: str) -> bool:
    if not isinstance(raw, bool):
        message = f"{label} must be a bool"
        raise TypeError(message)
    return raw


def _text(raw: object) -> str:
    if not isinstance(raw, str):
        message = "scenario_name must be a string"
        raise TypeError(message)
    return raw
