# Copyright 2026 the Noita RL contributors.
"""Scalar critic. Privileged state never leaves this module."""

from __future__ import annotations

import torch
from torch import Tensor, nn

_EMBED = 64


class ValueHead(nn.Module):
    """
    Map the GRU state, and optionally a privileged vector, to one value.

    With a privileged vector the trunk is ``(hidden + 64) -> hidden -> 1``,
    which is ``320 -> 256 -> 1`` for the GRU.
    """

    def __init__(self, in_dim: int, privileged_dim: int) -> None:
        """
        Build the optional privileged embedding and the value trunk.

        Args:
            in_dim: GRU width.
            privileged_dim: Critic-only vector width. Zero disables it.

        """
        super().__init__()
        self.privileged_dim = privileged_dim
        self.embed = nn.Linear(privileged_dim, _EMBED) if privileged_dim > 0 else None
        extra = _EMBED if privileged_dim > 0 else 0
        self.net = nn.Sequential(nn.Linear(in_dim + extra, in_dim), nn.SiLU(), nn.Linear(in_dim, 1))

    def forward(self, hidden: Tensor, privileged: Tensor | None) -> Tensor:
        """
        Estimate V(s).

        Args:
            hidden: GRU state ``[B, in_dim]``. The actor uses this same tensor.
            privileged: Critic-only state ``[B, privileged_dim]``, or none.

        Returns:
            Values ``[B]``.

        """
        if self.embed is None:
            return self.net(hidden).squeeze(-1)
        features = privileged if privileged is not None else _zeros(hidden, self.privileged_dim)
        return self.net(torch.cat((hidden, self.embed(features)), dim=-1)).squeeze(-1)


def _zeros(hidden: Tensor, width: int) -> Tensor:
    return torch.zeros(hidden.shape[0], width, device=hidden.device, dtype=hidden.dtype)
