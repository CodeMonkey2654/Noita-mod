# Copyright 2026 the Noita RL contributors.
"""Scripted combat and workshop oracle."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from noita_rl.agent.action_mask import open_mask
from noita_rl.agent.observation import FIRE_STAIN, GOAL_UX, GOAL_UY, HAS_GOAL
from noita_rl.agent.scripted_agent import ScriptedAgent
from noita_rl.agent.workshop_policy_head import DONE

from .support import agent_settings, same

if TYPE_CHECKING:
    from pathlib import Path

_PLAYER = 64
_ENTITIES = 4
_FEATURES = 24
_DX = 0
_DY = 1
_HIT = 12
_ENEMY = 20
_MOVE = 0
_VERTICAL = 1
_AIM = 2
_FIRE = 4
_ALT = 5
_RIGHT = 2
_UP = 1
_FIRE_ON = 1
_WATER = 3
_PICK = 1


def _observation() -> dict[str, np.ndarray]:
    player = np.zeros(_PLAYER, dtype=np.float32)
    player[HAS_GOAL] = 1
    player[GOAL_UX] = 1
    player[GOAL_UY] = -1
    player[FIRE_STAIN] = 1
    entities = np.zeros((_ENTITIES, _FEATURES), dtype=np.float32)
    entities[0, _DX] = 1
    entities[0, _DY] = 0
    entities[0, _HIT] = 1
    entities[0, _ENEMY] = 1
    mask = np.zeros(_ENTITIES, dtype=np.uint8)
    mask[0] = 1
    perks = np.ones((3, 8), dtype=np.float32)
    return {
        "player": player,
        "entities": entities,
        "entity_mask": mask,
        "workshop_perks": perks,
    }


class TestScriptedAgent:
    """The oracle walks toward the goal and picks the first perk."""

    def test_goal_threat_and_perk(self, tmp_path: Path) -> None:
        """A burning agent with a goal fires, moves, and selects a perk."""
        agent = ScriptedAgent(agent_settings())
        mask = open_mask(agent_settings().workshop_actions).mapping()
        action, hidden = agent.predict(_observation(), deterministic=True, action_mask=mask)
        combat = action["combat"]
        same(int(combat[_MOVE]), _RIGHT)
        same(int(combat[_VERTICAL]), _UP)
        same(int(combat[_AIM]), 0)
        same(int(combat[_FIRE]), _FIRE_ON)
        same(int(combat[_ALT]), _WATER)
        same(int(action["workshop"]), _PICK)
        same(tuple(hidden.shape), (0,))
        path = tmp_path / "scripted.txt"
        agent.save(path)
        agent.load(path)
        agent.learn(0)
        with pytest.raises(ValueError, match="total_steps"):
            agent.learn(-1)
        same(DONE, 0)
