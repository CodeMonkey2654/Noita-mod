# Copyright 2026 the Noita RL contributors.
"""Training-only prediction of the next combat step."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from noita_rl.agent.observation import (
    HAZARD_INDICES,
    HP_INDEX,
    MANA_STAT,
    PLAYER_WIDTH,
    WAND_ONEHOT_COUNT,
    WAND_ONEHOT_START,
    Observation,
)

_AUX = 3


class AuxiliaryReadout(nn.Module):
    """Predict ``(delta_hp, next_mana_frac, in_hazard)`` from the GRU state."""

    out_dim: int = _AUX

    def __init__(self, in_dim: int) -> None:
        """
        Build the linear readout.

        Args:
            in_dim: GRU width.

        """
        super().__init__()
        self.net = nn.Linear(in_dim, _AUX)

    def forward(self, hidden: Tensor) -> Tensor:
        """
        Project the hidden state.

        Args:
            hidden: GRU state ``[..., in_dim]``.

        Returns:
            Predictions ``[..., 3]``.

        """
        return self.net(hidden)


def auxiliary_target(current: Observation, following: Observation) -> Tensor:
    """
    Build the readout target from two successive observations.

    Args:
        current: Observation the policy just acted in.
        following: Observation after the step.

    Returns:
        Targets ``[B, 3]``.

    Raises:
        ValueError: The player vector is not the player width.

    """
    _require_player(current)
    _require_player(following)
    delta_hp = following.player[..., HP_INDEX] - current.player[..., HP_INDEX]
    hazard = following.player[..., list(HAZARD_INDICES)].amax(dim=-1)
    return torch.stack((delta_hp, _mana(following), hazard), dim=-1)


def _mana(observation: Observation) -> Tensor:
    stats = observation.wand_stats
    blank = torch.zeros(
        observation.player.shape[:-1],
        device=observation.player.device,
        dtype=observation.player.dtype,
    )
    if int(stats.shape[-1]) <= MANA_STAT or int(stats.shape[-2]) < 1:
        return blank
    slots = observation.player[..., WAND_ONEHOT_START : WAND_ONEHOT_START + WAND_ONEHOT_COUNT]
    index = slots.argmax(dim=-1).clamp(max=int(stats.shape[-2]) - 1)
    pick = index.view(*index.shape, 1, 1).expand(*index.shape, 1, stats.shape[-1])
    chosen = torch.gather(stats, dim=-2, index=pick).squeeze(-2)
    return chosen[..., MANA_STAT]


def _require_player(observation: Observation) -> None:
    if int(observation.player.shape[-1]) != PLAYER_WIDTH:
        message = f"player vector must have width {PLAYER_WIDTH}"
        raise ValueError(message)
