# Copyright 2026 the Noita RL contributors.
"""Seven masked combat heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from noita_rl.agent.combat_policy_head import CombatPolicyHead
from noita_rl.environment.action import NVEC

from .support import check, same, tensor_equal

_BATCH = 2
_WIDTH = 8
_WAND = 6
_FIRE = 4
_NEUTRAL = 0
_PREFERRED = 1


def _masks(
    disabled: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    rows: list[Tensor] = []
    for index, width in enumerate(NVEC):
        if index == disabled:
            mask = torch.zeros(_BATCH, width, dtype=torch.bool)
            mask[:, _NEUTRAL] = True
        else:
            mask = torch.ones(_BATCH, width, dtype=torch.bool)
        rows.append(mask)
    return (rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[6])


def _linear(module: nn.Module) -> nn.Linear:
    if not isinstance(module, nn.Linear):
        message = "combat head must be linear"
        raise TypeError(message)
    return module


def _prefer(head: CombatPolicyHead) -> None:
    with torch.no_grad():
        for module in head.heads:
            layer = _linear(module)
            layer.weight.zero_()
            layer.bias.zero_()
            if int(layer.bias.shape[0]) > _PREFERRED:
                layer.bias[_NEUTRAL] = -1
                layer.bias[_PREFERRED] = 1


class TestCombatPolicyHead:
    """Disabled combat heads stay at the neutral action."""

    def test_disabled_wand_is_neutral_with_zero_gradient(self) -> None:
        """An open fire head still learns while a closed wand head does not."""
        torch.manual_seed(0)
        head = CombatPolicyHead(_WIDTH, aim_conditioning=True)
        _prefer(head)
        hidden = torch.ones(_BATCH, _WIDTH)
        action, _log_prob, entropy, _logits = head(
            hidden,
            _masks(_WAND),
            deterministic=True,
        )
        tensor_equal(action[:, _WAND], torch.zeros(_BATCH, dtype=torch.long))
        tensor_equal(action[:, _FIRE], torch.ones(_BATCH, dtype=torch.long))
        check(float(entropy.detach().sum()) > 0.0, "open heads have no entropy")
        head.zero_grad()
        _scored_action, log_prob, _entropy, _scored_logits = head(
            hidden,
            _masks(_WAND),
            deterministic=True,
        )
        log_prob.sum().backward()
        wand = _linear(head.heads[_WAND])
        fire = _linear(head.heads[_FIRE])
        wand_grad = wand.weight.grad
        fire_grad = fire.weight.grad
        wand_moved = isinstance(wand_grad, Tensor) and int(torch.count_nonzero(wand_grad)) > 0
        check(not wand_moved, "wand received a gradient")
        fire_moved = isinstance(fire_grad, Tensor) and int(torch.count_nonzero(fire_grad)) > 0
        check(fire_moved, "fire received no gradient")
        same(head.nvec, NVEC)

    def test_every_disabled_head_has_zero_log_prob_entropy_and_gradient(self) -> None:
        """Neutral-only masks make the whole combat policy a zero score."""
        head = CombatPolicyHead(_WIDTH, aim_conditioning=True)
        _prefer(head)
        hidden = torch.ones(_BATCH, _WIDTH)
        masks = _masks(_WAND)
        closed = tuple(_neutral(mask) for mask in masks)
        action, log_prob, entropy, _logits = head(hidden, closed, deterministic=True)
        tensor_equal(action, torch.zeros(_BATCH, len(NVEC), dtype=torch.long))
        tensor_equal(log_prob, torch.zeros(_BATCH))
        tensor_equal(entropy, torch.zeros(_BATCH))
        head.zero_grad()
        log_prob.sum().backward()
        for module in head.heads:
            grad = _linear(module).weight.grad
            moved = isinstance(grad, Tensor) and int(torch.count_nonzero(grad)) > 0
            check(not moved, "a disabled combat head received a gradient")


def _neutral(mask: Tensor) -> Tensor:
    closed = torch.zeros_like(mask)
    closed[:, _NEUTRAL] = True
    return closed
