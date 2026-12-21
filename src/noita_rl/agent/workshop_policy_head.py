# Copyright 2026 the Noita RL contributors.
"""Masked categorical policy for paused Holy Mountain ops."""

from __future__ import annotations

from torch import Tensor, nn

from noita_rl.agent.masked_choice import masked_choice

# Opinionated layout. The env's mask is what makes an index legal.
# 0 DONE, 1..3 PICK_PERK, 4 REROLL, 5..10 BUY_SHOP_ITEM, then any extra ops.
DONE = 0


class WorkshopPolicyHead(nn.Module):
    """One masked categorical distribution over workshop operations."""

    def __init__(self, in_dim: int, n_actions: int) -> None:
        """
        Build the workshop logit layer.

        Args:
            in_dim: GRU width.
            n_actions: Width of the workshop Discrete space.

        """
        super().__init__()
        self.n_actions = n_actions
        self.linear = nn.Linear(in_dim, n_actions)

    def forward(
        self,
        hidden: Tensor,
        mask: Tensor,
        *,
        deterministic: bool,
        taken: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Sample or score the workshop op.

        Args:
            hidden: GRU state ``[B, in_dim]``.
            mask: Boolean legality ``[B, n_actions]``.
            deterministic: Take the mode.
            taken: Actions ``[B]`` to score instead of sampling.

        Returns:
            Action, log-prob, entropy, and logits.

        """
        choice = masked_choice(
            self.linear(hidden),
            mask,
            deterministic=deterministic,
            taken=taken,
        )
        return choice.action, choice.log_prob, choice.entropy, choice.logits
