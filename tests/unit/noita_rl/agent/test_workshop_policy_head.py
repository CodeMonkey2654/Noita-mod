# Copyright 2026 the Noita RL contributors.
"""Masked workshop head."""

from __future__ import annotations

from dataclasses import replace

import torch

from noita_rl.agent.workshop_policy_head import DONE, WorkshopPolicyHead
from noita_rl.environment.action import N_WORKSHOP
from noita_rl.environment.action_decoder import ActionDecoder
from noita_rl.environment.packet import Packet
from noita_rl.settings import EnvironmentSettings

from .support import check, same, tensor_equal

_BATCH = 2
_WIDTH = 8
_ACTIONS = 5
_REROLL = 4
_BUY = 5
_OFFERS = 6


class TestWorkshopPolicyHead:
    """A paused workshop head with only DONE legal is inert."""

    def test_disabled_workshop_is_neutral_with_zero_entropy_and_gradient(self) -> None:
        """The only legal op is 0, so entropy and the logit gradient are zero."""
        torch.manual_seed(0)
        head = WorkshopPolicyHead(_WIDTH, _ACTIONS)
        hidden = torch.ones(_BATCH, _WIDTH)
        mask = torch.zeros(_BATCH, _ACTIONS, dtype=torch.bool)
        mask[:, DONE] = True
        action, log_prob, entropy, _logits = head(hidden, mask, deterministic=True)
        tensor_equal(action, torch.zeros(_BATCH, dtype=torch.long))
        tensor_equal(log_prob, torch.zeros(_BATCH))
        tensor_equal(entropy, torch.zeros(_BATCH))
        same(DONE, 0)
        head.zero_grad()
        log_prob.sum().backward()
        grad = head.linear.weight.grad
        check(grad is None or int(torch.count_nonzero(grad)) == 0, "workshop received a gradient")

    def test_open_workshop_has_entropy(self) -> None:
        """Several legal ops produce a positive entropy."""
        torch.manual_seed(0)
        head = WorkshopPolicyHead(_WIDTH, _ACTIONS)
        hidden = torch.randn(_BATCH, _WIDTH)
        mask = torch.ones(_BATCH, _ACTIONS, dtype=torch.bool)
        _action, log_prob, entropy, _logits = head(hidden, mask, deterministic=False)
        check(float(entropy.detach().sum()) > 0.0, "open workshop has no entropy")
        head.zero_grad()
        log_prob.sum().backward()
        grad = head.linear.weight.grad
        missing = grad is None or int(torch.count_nonzero(grad)) == 0
        check(not missing, "open workshop has no gradient")

    def test_reroll_and_buy_follow_the_action_decoder(self) -> None:
        """Indices 4 and 5..10 are the decoder's reroll and shop buys."""
        decoder = ActionDecoder(EnvironmentSettings())
        open_shop = replace(Packet.zeros(), mode="workshop", shop_mask=(1 << _OFFERS) - 1)
        legal = decoder.mask(open_shop).workshop
        check(bool(legal[DONE]) and bool(legal[_REROLL]), "done or reroll is closed")
        check(bool(legal[_BUY : _BUY + _OFFERS].all()), "a buy index is closed")
        narrow = decoder.mask(replace(open_shop, shop_mask=1)).workshop
        check(bool(narrow[_BUY]), "the first buy is closed")
        check(not bool(narrow[_BUY + 1 : _BUY + _OFFERS].any()), "a closed buy stayed open")
        hidden = torch.zeros(1, _WIDTH)
        head = WorkshopPolicyHead(_WIDTH, N_WORKSHOP)
        with torch.no_grad():
            head.linear.weight.zero_()
            head.linear.bias.zero_()
            head.linear.bias[_REROLL] = 1
        reroll_mask = torch.as_tensor(legal, dtype=torch.bool).view(1, -1)
        reroll, _log_prob, _entropy, _logits = head(hidden, reroll_mask, deterministic=True)
        same(int(reroll), _REROLL)
        with torch.no_grad():
            head.linear.bias[_REROLL] = 0
            head.linear.bias[_BUY + _OFFERS - 1] = 5
            head.linear.bias[_BUY] = 1
        buy_mask = torch.as_tensor(narrow, dtype=torch.bool).view(1, -1)
        buy, _buy_log, _buy_entropy, _buy_logits = head(hidden, buy_mask, deterministic=True)
        same(int(buy), _BUY)
