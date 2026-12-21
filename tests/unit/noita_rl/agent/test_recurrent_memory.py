# Copyright 2026 the Noita RL contributors.
"""GRU reset and sequence parity."""

from __future__ import annotations

import torch

from noita_rl.agent.recurrent_memory import RecurrentMemory

from .support import check, same, tensor_equal

_BATCH = 3
_HIDDEN = 256
_TIME = 5
_RESET = 2
_ENV = 1


class TestRecurrentMemory:
    """Episode boundaries clear the hidden state."""

    def test_done_resets_before_the_step(self) -> None:
        """A done flag makes the step match a zero incoming state."""
        torch.manual_seed(0)
        memory = RecurrentMemory(_HIDDEN)
        same(memory.hidden_dim, _HIDDEN)
        features = torch.randn(_BATCH, _HIDDEN)
        hidden = torch.randn(_BATCH, _HIDDEN)
        done = torch.zeros(_BATCH)
        done[0] = 1
        reset, _next_reset = memory(features, hidden, done)
        fresh, _next_fresh = memory(features, torch.zeros_like(hidden), torch.zeros(_BATCH))
        tensor_equal(reset[0], fresh[0])
        check(not torch.equal(reset[_ENV], fresh[_ENV]), "open episode ignored its memory")

    def test_sequence_matches_step_by_step(self) -> None:
        """``forward_sequence`` matches replaying ``forward`` one step at a time."""
        torch.manual_seed(1)
        memory = RecurrentMemory(_HIDDEN)
        features = torch.randn(_TIME, _BATCH, _HIDDEN)
        hidden = torch.randn(_BATCH, _HIDDEN)
        done = torch.zeros(_TIME, _BATCH)
        done[_RESET, _ENV] = 1
        done[_RESET + 2, 0] = 1
        sequence = memory.forward_sequence(features, hidden, done)
        state = hidden
        steps = []
        for index in range(_TIME):
            output, state = memory(features[index], state, done[index])
            steps.append(output)
        tensor_equal(sequence, torch.stack(steps))

    def test_done_at_the_boundary_zeroes_the_next_step(self) -> None:
        """A done flag at step ``t + 1`` drops the hidden state written at ``t``."""
        torch.manual_seed(2)
        memory = RecurrentMemory(_HIDDEN)
        features = torch.randn(_TIME, _BATCH, _HIDDEN)
        hidden = torch.randn(_BATCH, _HIDDEN)
        done = torch.zeros(_TIME, _BATCH)
        boundary = 3
        done[boundary] = 1
        sequence = memory.forward_sequence(features, hidden, done)
        zeroed, _state = memory(features[boundary], sequence[boundary - 1], done[boundary])
        kept, _kept_state = memory(features[boundary], sequence[boundary - 1], torch.zeros(_BATCH))
        tensor_equal(sequence[boundary], zeroed)
        check(not torch.equal(sequence[boundary], kept), "the next step kept the old hidden state")
