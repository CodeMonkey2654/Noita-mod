# Copyright 2026 the Noita RL contributors.
"""Categorical head with an exact boolean mask."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import Categorical

_NEUTRAL = 0

_SINGLE = 1


@dataclass(frozen=True, slots=True, kw_only=True)
class MaskedChoice:
    """One masked sample, its log-prob, entropy, and the unmasked logits."""

    action: Tensor
    log_prob: Tensor
    entropy: Tensor
    logits: Tensor
    probs: Tensor


def masked_choice(
    logits: Tensor,
    mask: Tensor,
    *,
    deterministic: bool,
    taken: Tensor | None = None,
) -> MaskedChoice:
    """
    Score or sample a categorical whose illegal entries have probability 0.

    A head with a single legal action contributes zero entropy and no gradient.

    Args:
        logits: Unnormalized scores ``[B, K]``.
        mask: Boolean legality ``[B, K]``.
        deterministic: Take the mode instead of sampling.
        taken: Action to score. Sampling is skipped when this is set.

    Returns:
        The action and the masked distribution statistics.

    """
    legal = _at_least_one(mask)
    finite = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
    # Illegal scores, including 1e8 / inf / NaN, must not set the max.
    scored = finite.masked_fill(~legal, float("-inf"))
    shifted = scored - scored.max(dim=-1, keepdim=True).values
    weights = shifted.exp()
    probs = weights / weights.sum(dim=-1, keepdim=True)
    distribution = Categorical(probs=probs)
    action = _action(distribution, probs, deterministic=deterministic, taken=taken)
    log_prob = distribution.log_prob(action)
    entropy = distribution.entropy()
    single = legal.sum(dim=-1) == _SINGLE
    zeros = torch.zeros_like(log_prob)
    log_prob = torch.where(single, zeros, log_prob)
    entropy = torch.where(single, zeros, entropy)
    return MaskedChoice(
        action=action,
        log_prob=log_prob,
        entropy=entropy,
        logits=finite,
        probs=probs,
    )


def _at_least_one(mask: Tensor) -> Tensor:
    legal = mask.to(dtype=torch.bool)
    missing = ~legal.any(dim=-1, keepdim=True)
    neutral = torch.zeros_like(legal)
    neutral[..., _NEUTRAL] = True
    return legal | (missing & neutral)


def _action(
    distribution: Categorical,
    probs: Tensor,
    *,
    deterministic: bool,
    taken: Tensor | None,
) -> Tensor:
    if taken is not None:
        return taken
    if deterministic:
        return probs.argmax(dim=-1)
    return distribution.sample()
