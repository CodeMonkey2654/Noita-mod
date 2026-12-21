# Copyright 2026 the Noita RL contributors.
"""Fused encoder width."""

from __future__ import annotations

import torch

from noita_rl.agent.multimodal_encoder import MultimodalEncoder

from .support import actor_space, blank, same

_LATENT = 256
_BATCH = 1


class TestMultimodalEncoder:
    """The five branches fuse to the GRU width."""

    def test_real_space_fuses_to_256(self) -> None:
        """A real observation becomes a 256-d latent."""
        torch.manual_seed(0)
        encoder = MultimodalEncoder(actor_space())
        same(encoder.out_dim, _LATENT)
        same(encoder.grid.fine_dim, 128)
        same(encoder.grid.macro_dim, 64)
        same(encoder.entities.out_dim, 128)
        same(encoder.loadout.inventory_dim, 96)
        same(encoder.loadout.player_dim, 96)
        latent = encoder(blank(actor_space(), _BATCH))
        same(tuple(latent.shape), (_BATCH, _LATENT))
