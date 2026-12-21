# Copyright 2026 the Noita RL contributors.
"""Seven masked combat heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from noita_rl.agent.masked_choice import masked_choice
from noita_rl.environment.action import NVEC

# Index 0 is the neutral action on every head.
_AIM_ANGLE = 2
_AIM_RADIUS = 3
_FIRE = 4
_FIRE_OFF = 0


class CombatPolicyHead(nn.Module):
    """
    Factorized combat policy.

    When aim conditioning is on and ``fire`` is 0, the aim heads keep their
    sampled action but contribute neither log-prob nor entropy.
    """

    nvec: tuple[int, ...] = NVEC

    def __init__(self, in_dim: int, *, aim_conditioning: bool) -> None:
        """
        Build one linear layer per head.

        Args:
            in_dim: GRU width.
            aim_conditioning: Drop aim credit while the wand is not firing.

        """
        super().__init__()
        self.aim_conditioning = aim_conditioning
        self.heads = nn.ModuleList(nn.Linear(in_dim, width) for width in NVEC)

    def forward(
        self,
        hidden: Tensor,
        masks: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
        *,
        deterministic: bool,
        taken: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Sample or score every combat head.

        Args:
            hidden: GRU state ``[B, in_dim]``.
            masks: One boolean mask per head, in ``NVEC`` order.
            deterministic: Take each head's mode.
            taken: Actions ``[B, 7]`` to score instead of sampling.

        Returns:
            Actions, summed log-prob, summed entropy, and concatenated logits.

        """
        actions: list[Tensor] = []
        log_probs: list[Tensor] = []
        entropies: list[Tensor] = []
        logits: list[Tensor] = []
        for index, (layer, mask) in enumerate(zip(self.heads, masks, strict=True)):
            choice = masked_choice(
                layer(hidden),
                mask,
                deterministic=deterministic,
                taken=None if taken is None else taken[:, index],
            )
            actions.append(choice.action)
            log_probs.append(choice.log_prob)
            entropies.append(choice.entropy)
            logits.append(choice.logits)
        action = torch.stack(actions, dim=-1)
        log_prob = torch.stack(log_probs, dim=-1)
        entropy = torch.stack(entropies, dim=-1)
        log_prob, entropy = _condition_aim(action, log_prob, entropy, enabled=self.aim_conditioning)
        return action, log_prob.sum(dim=-1), entropy.sum(dim=-1), torch.cat(logits, dim=-1)


def _condition_aim(
    action: Tensor,
    log_prob: Tensor,
    entropy: Tensor,
    *,
    enabled: bool,
) -> tuple[Tensor, Tensor]:
    if not enabled:
        return log_prob, entropy
    firing = action[:, _FIRE] != _FIRE_OFF
    drop = torch.zeros_like(log_prob, dtype=torch.bool)
    drop[:, _AIM_ANGLE] = ~firing
    drop[:, _AIM_RADIUS] = ~firing
    zeros = torch.zeros_like(log_prob)
    return torch.where(drop, zeros, log_prob), torch.where(drop, zeros, entropy)
