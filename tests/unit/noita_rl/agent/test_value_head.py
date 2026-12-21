# Copyright 2026 the Noita RL contributors.
"""Critic value head."""

from __future__ import annotations

import torch

from noita_rl.agent.value_head import ValueHead

from .support import check, same

_HIDDEN = 8
_PRIVILEGED = 4
_BATCH = 2


class TestValueHead:
    """The privileged vector is optional and changes the value."""

    def test_privileged_vector_changes_the_value(self) -> None:
        """A different critic-only vector produces a different scalar."""
        torch.manual_seed(0)
        head = ValueHead(_HIDDEN, _PRIVILEGED)
        hidden = torch.randn(_BATCH, _HIDDEN)
        quiet = head(hidden, torch.zeros(_BATCH, _PRIVILEGED))
        loud = head(hidden, torch.ones(_BATCH, _PRIVILEGED))
        check(not torch.equal(quiet, loud), "privileged vector was ignored")
        same(tuple(quiet.shape), (_BATCH,))

    def test_zero_privileged_width_ignores_the_vector(self) -> None:
        """A width of zero builds no privileged embedding."""
        head = ValueHead(_HIDDEN, 0)
        check(head.embed is None, "embedding was built for a zero width")
        hidden = torch.zeros(_BATCH, _HIDDEN)
        value = head(hidden, None)
        same(tuple(value.shape), (_BATCH,))
