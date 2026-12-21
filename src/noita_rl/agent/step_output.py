# Copyright 2026 the Noita RL contributors.
"""Tensors produced by one actor-critic step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class StepOutput:
    """
    Actions, the active-mode score, and the next GRU state.

    ``combat_logits`` and ``workshop_logits`` are the actor outputs. They do
    not depend on ``privileged``.
    """

    combat: Tensor
    workshop: Tensor
    log_prob: Tensor
    entropy: Tensor
    value: Tensor
    hidden: Tensor
    aux: Tensor
    combat_logits: Tensor
    workshop_logits: Tensor
