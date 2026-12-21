# Copyright 2026 the Noita RL contributors.
"""One contiguous PPO sequence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from noita_rl.agent.observation import Observation


@dataclass(frozen=True, slots=True, kw_only=True)
class SequenceBatch:
    """Time-major rollout slice. ``valid`` is false for padding and desyncs."""

    observation: Observation
    combat: Tensor
    workshop: Tensor
    hidden: Tensor
    done: Tensor
    mode: Tensor
    privileged: Tensor
    old_log_prob: Tensor
    old_value: Tensor
    advantage: Tensor
    returns: Tensor
    valid: Tensor
    aux_target: Tensor
    move_mask: Tensor
    vertical_mask: Tensor
    aim_angle_mask: Tensor
    aim_radius_mask: Tensor
    fire_mask: Tensor
    alt_mask: Tensor
    wand_mask: Tensor
    workshop_mask: Tensor
