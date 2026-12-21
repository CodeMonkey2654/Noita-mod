# Copyright 2026 the Noita RL contributors.
"""Action-mask parsing."""

from __future__ import annotations

import numpy as np
import pytest

from noita_rl.agent.action_mask import neutral_mask, open_mask, read_action_mask
from noita_rl.environment.action import NVEC
from noita_rl.environment.environment import Environment
from noita_rl.settings import Settings

from .support import check, same

_WORKSHOP = 11


class TestActionMask:
    """Masks keep one legal index on every head."""

    def test_open_and_neutral_masks(self) -> None:
        """An open mask allows every index and a neutral mask allows only 0."""
        opened = open_mask(_WORKSHOP)
        same(tuple(int(opened.move.sum()) for _head in range(1)), (NVEC[0],))
        same(int(opened.workshop.shape[0]), _WORKSHOP)
        neutral = neutral_mask(NVEC[5])
        same(int(neutral.sum()), 1)
        check(bool(neutral[0]), "neutral index is closed")

    def test_environment_mask_parses(self) -> None:
        """The concrete environment publishes a mask the agent can read."""
        env = Environment(Settings(_env_file=None))
        _observation, info = env.reset(seed=0)
        parsed = read_action_mask(info["action_mask"], workshop_actions=299)
        same(tuple(parsed.move.shape), (NVEC[0],))
        same(int(parsed.workshop.shape[0]), 299)
        check(bool(parsed.fire.any()), "fire head has no legal action")
        env.close()

    def test_empty_head_is_rejected(self) -> None:
        """A head with no legal index is rejected."""
        payload = open_mask(_WORKSHOP).mapping()
        payload["move"] = np.zeros(NVEC[0], dtype=np.bool_)
        with pytest.raises(ValueError, match="at least one legal action"):
            read_action_mask(payload, workshop_actions=_WORKSHOP)
