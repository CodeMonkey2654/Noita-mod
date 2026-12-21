# Copyright 2026 the Noita RL contributors.
"""Actor-critic request."""

from __future__ import annotations

import torch

from .support import blank, request, same, tiny_space

_BATCH = 1
_HIDDEN = 256
_PRIVILEGED = 64


class TestActRequest:
    """A request carries the observation, memory, and masks together."""

    def test_request_keeps_the_privileged_vector(self) -> None:
        """The critic-only vector is stored without being mixed into the observation."""
        observation = blank(tiny_space())
        privileged = torch.arange(_PRIVILEGED, dtype=torch.float32).view(_BATCH, _PRIVILEGED)
        built = request(observation, torch.zeros(_BATCH, _HIDDEN), privileged)
        same(built.observation, observation)
        same(tuple(built.privileged.shape), (_BATCH, _PRIVILEGED))
        same(int(built.workshop_mask.shape[-1]), 11)
