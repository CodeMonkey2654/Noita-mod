# Copyright 2026 the Noita RL contributors.
"""Actor-critic step output."""

from __future__ import annotations

import torch

from noita_rl.agent.step_output import StepOutput

from .support import same

_BATCH = 1
_COMBAT = 7
_LOGITS = 3


class TestStepOutput:
    """A step output keeps actor logits beside the critic value."""

    def test_logits_are_stored(self) -> None:
        """Combat logits and the value occupy different fields."""
        output = StepOutput(
            combat=torch.zeros(_BATCH, _COMBAT, dtype=torch.long),
            workshop=torch.zeros(_BATCH, dtype=torch.long),
            log_prob=torch.zeros(_BATCH),
            entropy=torch.zeros(_BATCH),
            value=torch.ones(_BATCH),
            hidden=torch.zeros(_BATCH, 4),
            aux=torch.zeros(_BATCH, _LOGITS),
            combat_logits=torch.arange(_LOGITS, dtype=torch.float32).view(1, _LOGITS),
            workshop_logits=torch.zeros(_BATCH, 2),
        )
        same(float(output.value[0]), 1.0)
        same(tuple(output.combat_logits.shape), (_BATCH, _LOGITS))
