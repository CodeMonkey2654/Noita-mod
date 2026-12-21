# Copyright 2026 the Noita RL contributors.
"""Scores for one PPO sequence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class EvalOutput:
    """Log-prob, entropy, value, and auxiliary prediction for a sequence."""

    log_prob: Tensor
    entropy: Tensor
    value: Tensor
    aux: Tensor
