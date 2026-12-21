# Copyright 2026 the Noita RL contributors.
"""Two-scale material grids."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn

from noita_rl.agent.grid_encoder import GridEncoder
from noita_rl.environment.material_table import MATERIAL_PROPERTIES

from .support import actor_space, blank, check, same

_FINE = 128
_MACRO = 64
_CHANNELS = 32
_LAYERS = 3
_ACID = 11
_DPS = 4
_CLASSES = 24


class TestGridEncoder:
    """Fine and macro towers keep the material table and the locked widths."""

    def test_real_grids_pool_to_the_locked_widths(self) -> None:
        """Acid uses the content table, and the towers emit 128-d and 64-d."""
        encoder = GridEncoder(actor_space())
        properties = encoder.properties
        if not isinstance(properties, torch.Tensor):
            message = "property table missing"
            raise TypeError(message)
        width = int(MATERIAL_PROPERTIES.shape[1])
        same((int(properties.shape[0]), int(properties.shape[1])), (_CLASSES, width))
        same(float(properties[_ACID, _DPS]), float(MATERIAL_PROPERTIES[_ACID, _DPS]))
        fine_convs = [layer for layer in encoder.fine_tower if isinstance(layer, nn.Conv2d)]
        macro_convs = [layer for layer in encoder.macro_tower if isinstance(layer, nn.Conv2d)]
        same(len(fine_convs), _LAYERS)
        same(len(macro_convs), _LAYERS)
        observation = blank(actor_space())
        acid = replace(observation, grid_fine=torch.full_like(observation.grid_fine, _ACID))
        fine, macro, spatial = encoder(acid)
        same(tuple(fine.shape), (1, _FINE))
        same(tuple(macro.shape), (1, _MACRO))
        same(int(spatial.shape[1]), _CHANNELS)
        visited = acid.grid_macro.clone()
        visited[:, 1] = 1
        _fine_again, seen, _spatial_again = encoder(replace(acid, grid_macro=visited))
        check(not torch.equal(macro, seen), "visited channel was ignored")
