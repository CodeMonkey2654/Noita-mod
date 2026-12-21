# Copyright 2026 the Noita RL contributors.
"""Two-scale material grids to a vector plus a spatial map."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

from noita_rl.agent.schema import require_dict, vocab_size
from noita_rl.environment.material_table import MATERIAL_PROPERTIES

if TYPE_CHECKING:
    from gymnasium.spaces import Dict as DictSpace

    from noita_rl.agent.observation import Observation

_EMBED = 8
_PROPERTIES = 6
_WIDTH = 32
_LAYERS = 3
_KERNEL = 3
_STRIDE = 2
_FINE_DIM = 128
_MACRO_DIM = 64
_MACRO_CHANNEL = 1


class GridEncoder(nn.Module):
    """
    Encode ``grid_fine`` and ``grid_macro``.

    The fine tower returns the ``[B, 128]`` pool and the spatial map that
    entity sampling reads. The macro tower returns ``[B, 64]``.
    """

    fine_dim: int = _FINE_DIM
    macro_dim: int = _MACRO_DIM
    spatial_channels: int = _WIDTH

    def __init__(self, observation_space: DictSpace) -> None:
        """
        Build the embedding, the D-02 property table, and both towers.

        Args:
            observation_space: Dict space whose ``grid_fine`` high is the class count.

        """
        super().__init__()
        space = require_dict(observation_space)
        classes = vocab_size(space, "grid_fine")
        self.embedding = nn.Embedding(classes, _EMBED)
        self.register_buffer("properties", _properties(classes))
        fine_in = _EMBED + _PROPERTIES
        self.fine_tower = _tower(fine_in, _WIDTH)
        self.macro_tower = _tower(fine_in + _MACRO_CHANNEL, _WIDTH)
        self.fine_head = nn.Linear(_WIDTH, _FINE_DIM)
        self.macro_head = nn.Linear(_WIDTH, _MACRO_DIM)

    def forward(self, observation: Observation) -> tuple[Tensor, Tensor, Tensor]:
        """
        Encode one batched observation.

        Args:
            observation: Batched observation.

        Returns:
            Fine vector, macro vector, and the fine spatial feature map.

        """
        fine_map = self.fine_tower(self._paint(observation.grid_fine))
        macro_map = self.macro_tower(self._paint_macro(observation.grid_macro))
        fine = self.fine_head(fine_map.mean(dim=(2, 3)))
        macro = self.macro_head(macro_map.mean(dim=(2, 3)))
        return fine, macro, fine_map

    def _paint(self, classes: Tensor) -> Tensor:
        limit = self.embedding.num_embeddings - 1
        ids = classes.clamp(min=0, max=limit)
        embedded = self.embedding(ids)
        table = self.properties
        if not isinstance(table, Tensor):
            message = "material property table is missing"
            raise TypeError(message)
        props = table[ids]
        channels = torch.cat((embedded, props), dim=-1)
        return channels.permute(0, 3, 1, 2)

    def _paint_macro(self, grid: Tensor) -> Tensor:
        painted = self._paint(grid[:, 0])
        visited = grid[:, _MACRO_CHANNEL].unsqueeze(1).to(dtype=painted.dtype)
        return torch.cat((painted, visited), dim=1)


def _properties(classes: int) -> Tensor:
    table = torch.from_numpy(np.array(MATERIAL_PROPERTIES, dtype=np.float32, copy=True))
    if classes == table.shape[0]:
        return table
    if classes < table.shape[0]:
        return table[:classes]
    extra = table[-1:].repeat(classes - table.shape[0], 1)
    return torch.cat((table, extra), dim=0)


def _tower(in_channels: int, width: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = in_channels
    for _index in range(_LAYERS):
        layers.append(nn.Conv2d(current, width, kernel_size=_KERNEL, stride=_STRIDE, padding=1))
        layers.append(nn.SiLU())
        current = width
    return nn.Sequential(*layers)
