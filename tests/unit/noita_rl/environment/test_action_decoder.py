# Copyright 2026 the Noita RL contributors.
"""Workshop masks follow the shop bits, perk offers, and gold."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from noita_rl.environment.action import Action
from noita_rl.environment.action_decoder import ActionDecoder
from noita_rl.environment.packet import Packet
from noita_rl.settings import EnvironmentSettings

_REROLL = 4
_BUY = 5
_PRICE = 7
_COST = 2


def _open_shop(*, gold: int, shop_mask: int, price: float, cost: float) -> Packet:
    base = Packet.zeros()
    perks = np.array(base.workshop_perks, copy=True)
    perk_ids = np.array(base.workshop_perk_ids, copy=True)
    spells = np.array(base.workshop_spells, copy=True)
    perks[0, _COST] = np.float32(cost)
    perk_ids[0] = np.int64(1)
    spells[0, _PRICE] = np.float32(price)
    spells[1, _PRICE] = np.float32(price)
    return replace(
        base,
        mode="workshop",
        gold=gold,
        shop_mask=shop_mask,
        workshop_perks=perks,
        workshop_perk_ids=perk_ids,
        workshop_spells=spells,
    )


def test_reroll_and_buy_are_legal_when_the_shop_can_afford_them() -> None:
    """Done, the offered perk, reroll, and stocked buys stay open."""
    packet = _open_shop(gold=500, shop_mask=0b000101, price=0.08, cost=0.1)
    mask = ActionDecoder(EnvironmentSettings()).mask(packet)
    assert mask.allows("workshop", 0)
    assert mask.allows("workshop", 1)
    assert not mask.allows("workshop", 2)
    assert mask.allows("workshop", _REROLL)
    assert mask.allows("workshop", _BUY)
    assert not mask.allows("workshop", _BUY + 1)
    assert mask.allows("workshop", _BUY + 2)


def test_reroll_and_buy_close_when_gold_is_short() -> None:
    """A poor workshop can still leave, and cannot reroll or buy."""
    packet = _open_shop(gold=50, shop_mask=0b000001, price=0.08, cost=0.1)
    decoder = ActionDecoder(EnvironmentSettings())
    mask = decoder.mask(packet)
    assert mask.allows("workshop", 0)
    assert not mask.allows("workshop", _REROLL)
    assert not mask.allows("workshop", _BUY)
    action = Action(combat=np.zeros(7, dtype=np.int64), workshop=_REROLL)
    assert decoder.decode(action, packet).cmd == 0


def test_combat_keeps_the_shop_closed() -> None:
    """Combat ignores reroll and buy even when the shop bits are set."""
    packet = replace(_open_shop(gold=500, shop_mask=0b111111, price=0.01, cost=0.01), mode="combat")
    mask = ActionDecoder(EnvironmentSettings()).mask(packet)
    assert mask.allows("workshop", 0)
    assert not mask.allows("workshop", _REROLL)
    assert not mask.allows("workshop", _BUY)
