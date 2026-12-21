# Copyright 2026 the Noita RL contributors.
"""Sequence scores."""

from __future__ import annotations

import torch

from noita_rl.agent.eval_output import EvalOutput

from .support import same

_TIME = 2
_BATCH = 1
_AUX = 3


class TestEvalOutput:
    """Evaluation scores stay time-major."""

    def test_value_is_time_major(self) -> None:
        """Value, entropy, and the auxiliary prediction share the time axis."""
        output = EvalOutput(
            log_prob=torch.zeros(_TIME, _BATCH),
            entropy=torch.ones(_TIME, _BATCH),
            value=torch.full((_TIME, _BATCH), 0.5),
            aux=torch.zeros(_TIME, _BATCH, _AUX),
        )
        same(tuple(output.value.shape), (_TIME, _BATCH))
        same(float(output.entropy.sum()), float(_TIME))
        same(tuple(output.aux.shape), (_TIME, _BATCH, _AUX))
