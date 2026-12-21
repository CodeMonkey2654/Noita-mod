# Copyright 2026 the Noita RL contributors.
"""Uniform legal baseline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from noita_rl.agent.action_mask import open_mask
from noita_rl.agent.random_agent import RandomAgent

from .support import agent_settings, check, same

if TYPE_CHECKING:
    from pathlib import Path


class TestRandomAgent:
    """The baseline samples only legal indexes and restores its seed."""

    def test_deterministic_choice_save_and_load(self, tmp_path: Path) -> None:
        """Deterministic play picks the first legal index and load restarts the seed."""
        agent = RandomAgent(agent_settings(), seed=3)
        opened = open_mask(agent_settings().workshop_actions).mapping()
        action, hidden = agent.predict({}, deterministic=True, action_mask=opened)
        same(tuple(int(value) for value in action["combat"]), (0, 0, 0, 0, 0, 0, 0))
        same(int(action["workshop"]), 0)
        same(tuple(hidden.shape), (0,))
        sampled, _state = agent.predict({}, deterministic=False, action_mask=opened)
        path = tmp_path / "random.txt"
        agent.save(path)
        _again, _again_state = agent.predict({}, deterministic=False, action_mask=opened)
        agent.load(path)
        restored, _restored_state = agent.predict({}, deterministic=False, action_mask=opened)
        check(np.array_equal(restored["combat"], sampled["combat"]), "seed was not restored")
        agent.learn(0)
        with pytest.raises(ValueError, match="total_steps"):
            agent.learn(-1)
