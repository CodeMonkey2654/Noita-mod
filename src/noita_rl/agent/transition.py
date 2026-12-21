# Copyright 2026 the Noita RL contributors.
"""One vector step stored before GAE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from noita_rl.agent.observation import Observation


@dataclass(frozen=True, slots=True, kw_only=True)
class Transition:
    """A vectorized step. ``valid`` is false for desync rows."""

    observation: Observation
    combat: Tensor
    workshop: Tensor
    log_prob: Tensor
    value: Tensor
    hidden: Tensor
    done: Tensor
    reward: Tensor
    mode: Tensor
    privileged: Tensor
    valid: Tensor
    terminal: Tensor
    timeout: Tensor
    timeout_value: Tensor
    aux_target: Tensor
    move_mask: Tensor
    vertical_mask: Tensor
    aim_angle_mask: Tensor
    aim_radius_mask: Tensor
    fire_mask: Tensor
    alt_mask: Tensor
    wand_mask: Tensor
    workshop_mask: Tensor
