# Copyright 2026 the Noita RL contributors.
"""Lua frames decode, re-encode, and become actor observations."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from noita_rl.environment.observation import KEYS, Observation
from noita_rl.environment.observation_encoder import ObservationEncoder
from noita_rl.environment.packet import PACKET_SIZE, Packet

_FIXTURES = Path(__file__).resolve().parents[3] / "data" / "packet"
_NAMES = ("combat_basic", "combat_threats", "workshop_hm", "desync_edge")
_DERIVED = (11, 12, 13)


def test_golden_frames_round_trip() -> None:
    """Each fixture matches the decoder, the encoder, and the actor schema."""
    encoder = ObservationEncoder()
    for name in _NAMES:
        raw = (_FIXTURES / f"{name}.bin").read_bytes()
        assert len(raw) == PACKET_SIZE
        packet = Packet.decode(raw)
        assert packet.encode() == raw
        observation = encoder.encode(packet)
        assert tuple(observation) == KEYS
        assert "privileged_state" not in observation
        _matches_packet(packet, observation)
        if packet.mode == "combat":
            assert np.all(observation["workshop_spells"] == 0)
            assert np.all(observation["workshop_spell_ids"] == 0)
        else:
            assert np.array_equal(observation["workshop_spell_ids"], packet.workshop_spell_ids)


def _matches_packet(packet: Packet, observation: Observation) -> None:
    copied = (
        "grid_fine",
        "grid_macro",
        "entity_type",
        "entity_mask",
        "entity_grid_pos",
        "wand_stats",
        "wand_spells",
        "wand_spell_charges",
        "items",
        "item_material",
        "player",
        "owned_perks",
    )
    for key in copied:
        if packet.mode != "workshop" and key == "owned_perks":
            assert np.all(observation[key] == 0)
            continue
        assert np.array_equal(observation[key], getattr(packet, key))
    entities = np.array(observation["entities"], copy=True)
    entities[:, _DERIVED] = packet.entities[:, _DERIVED]
    assert np.array_equal(entities, packet.entities)
