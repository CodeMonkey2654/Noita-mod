# Copyright 2026 the Noita RL contributors.
"""Entity tokens with UECD grid sampling and a 2-layer set transformer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional

from noita_rl.agent.schema import box_shape, require_dict, vocab_size
from noita_rl.environment.content_tables import ENTITY_CONTENT

if TYPE_CHECKING:
    from gymnasium.spaces import Dict as DictSpace

    from noita_rl.agent.observation import Observation

_TOKEN = 64
_OUT = 128
_TYPE_EMBED = 16
_CONTENT = 12
_HEADS = 4
_FEEDFORWARD = 128
_LAYERS = 2
_FIRST = 0


class EntitySetEncoder(nn.Module):
    """
    Sample terrain at each entity, then pool a permutation-invariant set.

    Masked entities are padding: they do not attend and they add nothing to
    the pooled context.
    """

    out_dim: int = _OUT
    token_dim: int = _TOKEN

    def __init__(self, observation_space: DictSpace, spatial_channels: int) -> None:
        """
        Build the type table and the ORBiT encoder.

        Args:
            observation_space: Dict space. Entity count and type vocab come from it.
            spatial_channels: Channel count of ``GridEncoder``'s fine map.

        """
        super().__init__()
        space = require_dict(observation_space)
        _slots, features = box_shape(space, "entities")
        self.type_vocab = vocab_size(space, "entity_type")
        self.type_embed = nn.Embedding(self.type_vocab, _TYPE_EMBED)
        self.register_buffer("content", _content(self.type_vocab))
        incoming = features + _TYPE_EMBED + _CONTENT + spatial_channels
        self.project = nn.Sequential(
            nn.Linear(incoming, _TOKEN),
            nn.LayerNorm(_TOKEN),
            nn.SiLU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=_TOKEN,
            nhead=_HEADS,
            dim_feedforward=_FEEDFORWARD,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=_LAYERS,
            enable_nested_tensor=False,
        )

    def forward(self, observation: Observation, spatial: Tensor) -> tuple[Tensor, Tensor]:
        """
        Fuse entities with the spatial map.

        ``entity_grid_pos`` is ``(row, col)`` in ``[-1, 1]``. ``grid_sample``
        wants ``(x, y)``, so the coordinates are swapped here.

        Args:
            observation: Batched observation.
            spatial: Fine feature map ``[B, C, H, W]``.

        Returns:
            Context ``[B, 128]`` and tokens ``[B, N, 64]``.

        """
        tokens = self._tokens(observation, spatial)
        mask = observation.entity_mask.to(dtype=torch.bool)
        encoded = self._attend(tokens, mask)
        return _pool(encoded, mask), encoded

    def _tokens(self, observation: Observation, spatial: Tensor) -> Tensor:
        sampled = _sample(spatial, observation.entity_grid_pos)
        mask = observation.entity_mask.unsqueeze(-1).to(dtype=sampled.dtype)
        sampled = sampled * mask
        ids = observation.entity_type.clamp(min=0, max=self.type_vocab - 1)
        table = self.content
        if not isinstance(table, Tensor):
            message = "entity content table is missing"
            raise TypeError(message)
        features = observation.entities * mask
        fused = torch.cat((features, self.type_embed(ids), table[ids], sampled), dim=-1)
        return self.project(fused) * mask

    def _attend(self, tokens: Tensor, mask: Tensor) -> Tensor:
        # An all-pad row would make softmax NaN, so token 0 is temporarily visible.
        safe = mask.clone()
        safe[:, _FIRST] = True
        encoded = self.transformer(tokens, src_key_padding_mask=~safe)
        return encoded * mask.unsqueeze(-1).to(dtype=encoded.dtype)


def _sample(spatial: Tensor, position: Tensor) -> Tensor:
    column = position[..., 1]
    row = position[..., _FIRST]
    grid = torch.stack((column, row), dim=-1).unsqueeze(2)
    sampled = functional.grid_sample(
        spatial,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return sampled.squeeze(-1).transpose(1, 2)


def _pool(tokens: Tensor, mask: Tensor) -> Tensor:
    weight = mask.unsqueeze(-1).to(dtype=tokens.dtype)
    count = weight.sum(dim=1).clamp(min=1.0)
    mean = (tokens * weight).sum(dim=1) / count
    filled = tokens.masked_fill(~mask.unsqueeze(-1), torch.finfo(tokens.dtype).min)
    maximum = filled.max(dim=1).values
    any_valid = mask.any(dim=1, keepdim=True)
    maximum = torch.where(any_valid, maximum, torch.zeros_like(maximum))
    mean = torch.where(any_valid, mean, torch.zeros_like(mean))
    return torch.cat((mean, maximum), dim=-1)


def _content(vocab: int) -> Tensor:
    table = torch.from_numpy(np.array(ENTITY_CONTENT, dtype=np.float32, copy=True))
    if vocab == table.shape[0]:
        return table
    if vocab < table.shape[0]:
        return table[:vocab]
    extra = table[-1:].repeat(vocab - table.shape[0], 1)
    return torch.cat((table, extra), dim=0)
