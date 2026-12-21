# Copyright 2026 the Noita RL contributors.
"""Stored vector step."""

from __future__ import annotations

from .support import (
    blank,
    check,
    column,
    combat_mode,
    flags,
    same,
    tiny_space,
    transition,
)

_BATCH = 1


class TestTransition:
    """A transition keeps the reward and the terminal bit that GAE reads."""

    def test_fields_round_trip(self) -> None:
        """Reward, value, and the terminal flag are stored unchanged."""
        stored = transition(
            blank(tiny_space()),
            column(1.5),
            column(0.25),
            combat_mode(_BATCH),
            (
                flags(_BATCH, on=True),
                flags(_BATCH, on=False),
                flags(_BATCH, on=False),
                column(0.0),
            ),
        )
        same(float(stored.reward[0]), 1.5)
        same(float(stored.value[0]), 0.25)
        check(not bool(stored.terminal[0]), "terminal was set")
        check(bool(stored.valid[0]), "row was invalid")
