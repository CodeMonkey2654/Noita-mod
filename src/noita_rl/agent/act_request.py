# Copyright 2026 the Noita RL contributors.
"""One actor-critic step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from noita_rl.agent.observation import Observation


@dataclass(frozen=True, slots=True, kw_only=True)
class ActRequest:
    """Observation, memory, masks, and the critic-only privileged vector."""

    observation: Observation
    hidden: Tensor
    done: Tensor
    privileged: Tensor
    mode: Tensor
    deterministic: bool
    move_mask: Tensor
    vertical_mask: Tensor
    aim_angle_mask: Tensor
    aim_radius_mask: Tensor
    fire_mask: Tensor
    alt_mask: Tensor
    wand_mask: Tensor
    workshop_mask: Tensor
