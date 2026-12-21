# Copyright 2026 the Noita RL contributors.
"""Step-info parsing."""

from __future__ import annotations

import numpy as np
import pytest

from noita_rl.agent.step_info import read_step_info
from noita_rl.environment.environment import Environment
from noita_rl.settings import Settings

from .support import check, same

_PRIVILEGED = 64
_WORKSHOP = 299


class TestStepInfo:
    """Environment info becomes the critic's step record."""

    def test_real_reset_info(self) -> None:
        """A reset info mapping carries combat mode and a 64-d privileged vector."""
        env = Environment(Settings(_env_file=None))
        _observation, info = env.reset(seed=0)
        parsed = read_step_info(info, workshop_actions=_WORKSHOP, privileged_dim=_PRIVILEGED)
        same(parsed.mode, "combat")
        same(parsed.outcome, "")
        same(tuple(parsed.privileged_state.shape), (_PRIVILEGED,))
        check(parsed.episode is None, "reset invented an episode")
        same(parsed, read_step_info(parsed, workshop_actions=_WORKSHOP, privileged_dim=_PRIVILEGED))
        env.close()

    def test_bad_mode_is_rejected(self) -> None:
        """An unknown mode string is rejected."""
        with pytest.raises(ValueError, match="mode must be"):
            read_step_info(
                {"mode": "menu", "privileged_state": np.zeros(_PRIVILEGED, dtype=np.float32)},
                workshop_actions=_WORKSHOP,
                privileged_dim=_PRIVILEGED,
            )
