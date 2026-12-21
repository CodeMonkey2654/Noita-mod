# Copyright 2026 the Noita RL contributors.
"""Fuse grid, entity, and loadout encoders into the GRU input."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from noita_rl.agent.entity_set_encoder import EntitySetEncoder
from noita_rl.agent.grid_encoder import GridEncoder
from noita_rl.agent.loadout_encoder import LoadoutEncoder
from noita_rl.agent.schema import require_dict

if TYPE_CHECKING:
    from gymnasium.spaces import Dict as DictSpace

    from noita_rl.agent.observation import Observation

_Z = 256


class MultimodalEncoder(nn.Module):
    """
    Concrete encoder.

    shortcut: concrete MultimodalEncoder, extract a protocol when adding alternate encoders.
    """

    out_dim: int = _Z

    def __init__(self, observation_space: DictSpace) -> None:
        """
        Build the three branches and the fusion layer.

        Args:
            observation_space: Dict space. Input ranks are read from it.

        """
        super().__init__()
        space = require_dict(observation_space)
        self.grid = GridEncoder(space)
        self.entities = EntitySetEncoder(space, self.grid.spatial_channels)
        self.loadout = LoadoutEncoder(space)
        width = (
            self.grid.fine_dim
            + self.grid.macro_dim
            + self.entities.out_dim
            + self.loadout.inventory_dim
            + self.loadout.player_dim
        )
        self.project = nn.Sequential(nn.Linear(width, _Z), nn.LayerNorm(_Z), nn.SiLU())

    def forward(self, observation: Observation) -> Tensor:
        """
        Fuse one batched observation.

        Args:
            observation: Batched observation.

        Returns:
            Latent ``z`` of shape ``[B, 256]``.

        """
        fine, macro, spatial = self.grid(observation)
        context, _tokens = self.entities(observation, spatial)
        inventory, player = self.loadout(observation)
        fused = torch.cat((fine, macro, context, inventory, player), dim=-1)
        return self.project(fused)
