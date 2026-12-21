# Copyright 2026 the Noita RL contributors.
"""GRU memory with an exact reset on episode boundaries."""

from __future__ import annotations

import torch
from torch import Tensor, nn

_ONE = 1.0


class RecurrentMemory(nn.Module):
    """One-layer GRU. ``done`` zeros the hidden state before that step."""

    def __init__(self, hidden_dim: int) -> None:
        """
        Allocate the GRU.

        Args:
            hidden_dim: Input and hidden width. The fusion uses 256.

        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

    def initial_state(self, batch: int, device: torch.device) -> Tensor:
        """
        Return zeros for a new batch of episodes.

        Args:
            batch: Batch size.
            device: Destination device.

        Returns:
            Hidden state ``[B, hidden]``.

        """
        return torch.zeros(batch, self.hidden_dim, device=device)

    def forward(self, features: Tensor, hidden: Tensor, done: Tensor) -> tuple[Tensor, Tensor]:
        """
        Advance one step.

        Args:
            features: Latent ``[B, hidden]``.
            hidden: Incoming state ``[B, hidden]``.
            done: Ones where this step starts a new episode.

        Returns:
            Output and the next hidden state, both ``[B, hidden]``.

        """
        reset = done.to(dtype=features.dtype).reshape(-1, 1)
        incoming = hidden * (_ONE - reset)
        output, nxt = self.gru(features.unsqueeze(1), incoming.unsqueeze(0))
        return output.squeeze(1), nxt.squeeze(0)

    def forward_sequence(self, features: Tensor, hidden: Tensor, done: Tensor) -> Tensor:
        """
        Replay ``forward`` across time.

        Args:
            features: Latent sequence ``[T, B, hidden]``.
            hidden: State before the first step ``[B, hidden]``.
            done: Reset flags ``[T, B]``.

        Returns:
            Outputs ``[T, B, hidden]``.

        """
        state = hidden
        outputs: list[Tensor] = []
        for index in range(int(features.shape[0])):
            output, state = self.forward(features[index], state, done[index])
            outputs.append(output)
        return torch.stack(outputs, dim=0)
