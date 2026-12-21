# Copyright 2026 the Noita RL contributors.
"""Two-timescale GAE."""

from __future__ import annotations

import pytest
import torch

from noita_rl.agent.rollout_buffer import RolloutBuffer, _normalize_advantage

from .support import (
    blank,
    check,
    column,
    combat_mode,
    flags,
    gae_settings,
    tensor_equal,
    tiny_space,
    transition,
    workshop_mode,
)

_BATCH = 1
_COMBAT = 0.5
_WORKSHOP = 0.25
_LAMBDA = 0.5
_STEPS = 2
_TRACE = 3
_REWARD = 1.0
_VALUE = 0.5
_BOOTSTRAP = 1.0
_INVALID_REWARD = 5.0
_INVALID_VALUE = 9.0


def _mark(
    *,
    valid: bool,
    terminal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _timeout_mark(valid=valid, terminal=terminal, timeout=False, value=0.0)


def _timeout_mark(
    *,
    valid: bool,
    terminal: bool,
    timeout: bool,
    value: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        flags(_BATCH, on=valid),
        flags(_BATCH, on=terminal),
        flags(_BATCH, on=timeout),
        column(value),
    )


def _advantage(*, terminal_last: bool, workshop_gamma: float) -> torch.Tensor:
    settings = gae_settings(_STEPS, _STEPS, _COMBAT, workshop_gamma, _LAMBDA)
    observation = blank(tiny_space())
    buffer = RolloutBuffer(settings, _BATCH)
    buffer.add(
        transition(
            observation,
            column(_REWARD),
            column(_VALUE),
            combat_mode(_BATCH),
            _mark(valid=True, terminal=False),
        ),
    )
    buffer.add(
        transition(
            observation,
            column(_REWARD),
            column(_VALUE),
            workshop_mode(_BATCH),
            _mark(valid=True, terminal=terminal_last),
        ),
    )
    buffer.finish(column(_BOOTSTRAP))
    return buffer.sequences()[0].advantage


class TestRolloutBuffer:
    """GAE uses one discount per mode and bootstraps only through truncation."""

    def test_two_timescale_reference(self) -> None:
        """Mixed combat and workshop discounts match the hand-computed return."""
        # step 1 (workshop): 1 + 0.25 * 1 - 0.5 = 0.75
        # step 0 (combat): 1 + 0.5 * 0.5 - 0.5 + 0.5 * 0.5 * 0.75 = 0.9375
        advantage = _advantage(terminal_last=False, workshop_gamma=_WORKSHOP)
        tensor_equal(advantage, torch.tensor([[0.9375], [0.75]]))

    def test_true_termination_drops_the_bootstrap(self) -> None:
        """A terminal last step ignores the following value."""
        # step 1: 1 - 0.5 = 0.5
        # step 0: 0.75 + 0.5 * 0.5 * 0.5 = 0.875
        advantage = _advantage(terminal_last=True, workshop_gamma=_WORKSHOP)
        tensor_equal(advantage, torch.tensor([[0.875], [0.5]]))

    def test_truncation_keeps_a_larger_advantage_than_termination(self) -> None:
        """Truncation bootstraps and true termination does not."""
        truncated = _advantage(terminal_last=False, workshop_gamma=_WORKSHOP)
        terminated = _advantage(terminal_last=True, workshop_gamma=_WORKSHOP)
        tensor_equal(truncated[1] - terminated[1], torch.tensor([0.25]))

    def test_invalid_row_cuts_the_trace(self) -> None:
        """A desync contributes nothing and blocks the previous bootstrap."""
        settings = gae_settings(_TRACE, _TRACE, _COMBAT, _COMBAT, 1.0)
        observation = blank(tiny_space())
        buffer = RolloutBuffer(settings, _BATCH)
        buffer.add(
            transition(
                observation,
                column(_REWARD),
                column(0.0),
                combat_mode(_BATCH),
                _mark(valid=True, terminal=False),
            ),
        )
        buffer.add(
            transition(
                observation,
                column(_INVALID_REWARD),
                column(_INVALID_VALUE),
                combat_mode(_BATCH),
                _mark(valid=False, terminal=True),
            ),
        )
        buffer.add(
            transition(
                observation,
                column(_REWARD),
                column(0.0),
                combat_mode(_BATCH),
                _mark(valid=True, terminal=False),
            ),
        )
        buffer.finish(column(0.0))
        tensor_equal(buffer.sequences()[0].advantage, torch.tensor([[1.0], [0.0], [1.0]]))

    def test_sequences_require_finish(self) -> None:
        """Advantages are unavailable before ``finish``."""
        settings = gae_settings(1, 1, _COMBAT, _COMBAT, 1.0)
        buffer = RolloutBuffer(settings, _BATCH)
        buffer.add(
            transition(
                blank(tiny_space()),
                column(_REWARD),
                column(_VALUE),
                combat_mode(_BATCH),
                _mark(valid=True, terminal=False),
            ),
        )
        with pytest.raises(RuntimeError):
            buffer.sequences()

    def test_constant_and_single_step_advantages_stay_finite(self) -> None:
        """Zero variance and a one-step return do not produce NaN or Inf."""
        observation = blank(tiny_space())
        settings = gae_settings(1, 1, _COMBAT, _WORKSHOP, _LAMBDA)
        buffer = RolloutBuffer(settings, _BATCH)
        buffer.add(
            transition(
                observation,
                column(_REWARD),
                column(_REWARD),
                combat_mode(_BATCH),
                _mark(valid=True, terminal=False),
            ),
        )
        buffer.finish(column(_REWARD))
        single = buffer.sequences()[0].advantage
        check(bool(torch.isfinite(single).all()), "single-step advantage is not finite")
        constant = torch.ones(2, 1)
        valid = torch.ones(2, 1, dtype=torch.bool)
        normalized = _normalize_advantage(constant, valid)
        tensor_equal(normalized, torch.zeros(2, 1))
        check(bool(torch.isfinite(normalized).all()), "zero-variance advantage is not finite")
        lone = _normalize_advantage(single, torch.ones_like(single, dtype=torch.bool))
        check(bool(torch.isfinite(lone).all()), "normalized single step is not finite")

    def test_mid_rollout_timeout_cuts_the_trace_and_uses_its_own_value(self) -> None:
        """A timeout bootstraps from ``V(s_timeout)`` and ignores the next episode."""
        settings = gae_settings(_TRACE, _TRACE, _COMBAT, _COMBAT, 1.0)
        observation = blank(tiny_space())
        buffer = RolloutBuffer(settings, _BATCH)
        buffer.add(
            transition(
                observation,
                column(0.0),
                column(0.0),
                combat_mode(_BATCH),
                _timeout_mark(valid=True, terminal=False, timeout=False, value=0.0),
            ),
        )
        buffer.add(
            transition(
                observation,
                column(_REWARD),
                column(0.0),
                combat_mode(_BATCH),
                _timeout_mark(valid=True, terminal=False, timeout=True, value=2.0),
            ),
        )
        buffer.add(
            transition(
                observation,
                column(10.0),
                column(7.0),
                combat_mode(_BATCH),
                _timeout_mark(valid=True, terminal=True, timeout=False, value=0.0),
            ),
        )
        buffer.finish(column(0.0))
        base = buffer.sequences()[0].advantage
        # 1 + 0.5 * 2 - 0 = 2, with no lambda * A_{t+1}.
        tensor_equal(base[1], torch.tensor([2.0]))
        leaked = RolloutBuffer(settings, _BATCH)
        leaked.add(
            transition(
                observation,
                column(0.0),
                column(0.0),
                combat_mode(_BATCH),
                _timeout_mark(valid=True, terminal=False, timeout=False, value=0.0),
            ),
        )
        leaked.add(
            transition(
                observation,
                column(_REWARD),
                column(0.0),
                combat_mode(_BATCH),
                _timeout_mark(valid=True, terminal=False, timeout=True, value=2.0),
            ),
        )
        leaked.add(
            transition(
                observation,
                column(100.0),
                column(50.0),
                combat_mode(_BATCH),
                _timeout_mark(valid=True, terminal=True, timeout=False, value=0.0),
            ),
        )
        leaked.finish(column(0.0))
        tensor_equal(leaked.sequences()[0].advantage[1], base[1])
        shifted = RolloutBuffer(settings, _BATCH)
        shifted.add(
            transition(
                observation,
                column(0.0),
                column(0.0),
                combat_mode(_BATCH),
                _timeout_mark(valid=True, terminal=False, timeout=False, value=0.0),
            ),
        )
        shifted.add(
            transition(
                observation,
                column(_REWARD),
                column(0.0),
                combat_mode(_BATCH),
                _timeout_mark(valid=True, terminal=False, timeout=True, value=4.0),
            ),
        )
        shifted.add(
            transition(
                observation,
                column(10.0),
                column(7.0),
                combat_mode(_BATCH),
                _timeout_mark(valid=True, terminal=True, timeout=False, value=0.0),
            ),
        )
        shifted.finish(column(0.0))
        # gamma * (4 - 2) = 1, so the advantage moves from 2 to 3.
        tensor_equal(shifted.sequences()[0].advantage[1], torch.tensor([3.0]))
