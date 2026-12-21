# Copyright 2026 the Noita RL contributors.
"""Wands, flasks, ego state, and paused workshop records."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn

from noita_rl.agent.schema import box_shape, require_dict, vocab_size
from noita_rl.environment.content_tables import SPELL_CONTENT

if TYPE_CHECKING:
    from gymnasium.spaces import Dict as DictSpace

    from noita_rl.agent.observation import Observation

_SPELL_EMBED = 16
_SPELL_CONTENT = 16
_BIOME_EMBED = 16
_HIDDEN = 32
_INVENTORY = 96
_PLAYER = 96
_KERNEL = 3
_EMPTY = 0
_CHARGE = 1


class LoadoutEncoder(nn.Module):
    """
    Project combat loadout and the player vector.

    Ordered spell slots go through a residual 1-D convolution so a trigger,
    modifier, and projectile keep their order. Workshop records are added
    only through their own projection; zero workshop inputs stay inert apart
    from that branch's bias.
    """

    inventory_dim: int = _INVENTORY
    player_dim: int = _PLAYER

    def __init__(self, observation_space: DictSpace) -> None:
        """
        Size every embedding from the observation space.

        Args:
            observation_space: Dict space.

        """
        super().__init__()
        space = require_dict(observation_space)
        spell_vocab = vocab_size(space, "wand_spells")
        self.spell_embed = nn.Embedding(spell_vocab, _SPELL_EMBED)
        self.register_buffer("spell_content", _spell_table(spell_vocab))
        self.material_embed = nn.Embedding(vocab_size(space, "item_material"), _SPELL_EMBED)
        self.biome_embed = nn.Embedding(vocab_size(space, "biome_id"), _BIOME_EMBED)
        self.perk_embed = nn.Embedding(vocab_size(space, "workshop_perk_ids"), _SPELL_EMBED)
        self.workshop_spell_embed = nn.Embedding(
            vocab_size(space, "workshop_spell_ids"),
            _SPELL_EMBED,
        )
        channels = _SPELL_EMBED + _SPELL_CONTENT + _CHARGE
        self.spell_conv = nn.Conv1d(channels, channels, kernel_size=_KERNEL, padding=1)
        stat_width = box_shape(space, "wand_stats")[-1]
        self.wand_proj = nn.Linear(channels + stat_width, _HIDDEN)
        self.item_proj = nn.Linear(box_shape(space, "items")[-1] + _SPELL_EMBED, _HIDDEN)
        spell_width = box_shape(space, "workshop_spells")[-1]
        self.workshop_spell_proj = nn.Linear(spell_width + _SPELL_EMBED, _HIDDEN)
        perk_width = box_shape(space, "workshop_perks")[-1]
        self.perk_proj = nn.Linear(perk_width + _SPELL_EMBED, _HIDDEN)
        self.owned_proj = nn.Linear(box_shape(space, "owned_perks")[-1], _HIDDEN)
        self.inventory_head = nn.Sequential(
            nn.Linear(_HIDDEN * 3, _INVENTORY),
            nn.LayerNorm(_INVENTORY),
            nn.SiLU(),
        )
        player_width = box_shape(space, "player")[-1]
        self.player_head = nn.Sequential(
            nn.Linear(player_width + _BIOME_EMBED, _PLAYER),
            nn.LayerNorm(_PLAYER),
            nn.SiLU(),
            nn.Linear(_PLAYER, _PLAYER),
            nn.LayerNorm(_PLAYER),
            nn.SiLU(),
        )

    def forward(self, observation: Observation) -> tuple[Tensor, Tensor]:
        """
        Encode loadout and ego state.

        Args:
            observation: Batched observation.

        Returns:
            Inventory vector ``[B, 96]`` and player vector ``[B, 96]``.

        """
        inventory = self.inventory_head(
            torch.cat(
                (self._wands(observation), self._items(observation), self._workshop(observation)),
                dim=-1,
            ),
        )
        player = self.player_head(torch.cat((observation.player, self._biome(observation)), dim=-1))
        return inventory, player

    def _wands(self, observation: Observation) -> Tensor:
        sequence = self._spell_sequence(observation.wand_spells, observation.wand_spell_charges)
        stats = torch.cat((sequence, observation.wand_stats), dim=-1)
        return self.wand_proj(stats).mean(dim=1)

    def _spell_sequence(self, spell_ids: Tensor, charges: Tensor) -> Tensor:
        ids = spell_ids.clamp(min=0, max=self.spell_embed.num_embeddings - 1)
        table = self.spell_content
        if not isinstance(table, Tensor):
            message = "spell content table is missing"
            raise TypeError(message)
        present = (spell_ids != _EMPTY).unsqueeze(-1).to(dtype=charges.dtype)
        features = (
            torch.cat((self.spell_embed(ids), table[ids], charges.unsqueeze(-1)), dim=-1) * present
        )
        batch, wands, length, channels = features.shape
        flat = features.reshape(batch * wands, length, channels).transpose(1, 2)
        mixed = self.spell_conv(flat) + flat
        pooled = mixed.mean(dim=-1)
        return pooled.reshape(batch, wands, channels)

    def _items(self, observation: Observation) -> Tensor:
        ids = observation.item_material.clamp(min=0, max=self.material_embed.num_embeddings - 1)
        tokens = torch.cat((observation.items, self.material_embed(ids)), dim=-1)
        return self.item_proj(tokens).mean(dim=1)

    def _workshop(self, observation: Observation) -> Tensor:
        spells = self._workshop_spells(observation)
        perks = self._perks(observation)
        owned = self.owned_proj(observation.owned_perks)
        return spells + perks + owned

    def _workshop_spells(self, observation: Observation) -> Tensor:
        ids = observation.workshop_spell_ids.clamp(
            min=0,
            max=self.workshop_spell_embed.num_embeddings - 1,
        )
        tokens = self.workshop_spell_proj(
            torch.cat((observation.workshop_spells, self.workshop_spell_embed(ids)), dim=-1),
        )
        present = (observation.workshop_spell_ids != _EMPTY).unsqueeze(-1).to(dtype=tokens.dtype)
        return (tokens * present).sum(dim=1) / present.sum(dim=1).clamp(min=1.0)

    def _perks(self, observation: Observation) -> Tensor:
        ids = observation.workshop_perk_ids.clamp(min=0, max=self.perk_embed.num_embeddings - 1)
        tokens = torch.cat((observation.workshop_perks, self.perk_embed(ids)), dim=-1)
        return self.perk_proj(tokens).mean(dim=1)

    def _biome(self, observation: Observation) -> Tensor:
        ids = observation.biome_id.clamp(min=0, max=self.biome_embed.num_embeddings - 1)
        return self.biome_embed(ids)


def _spell_table(vocab: int) -> Tensor:
    table = torch.from_numpy(np.array(SPELL_CONTENT, dtype=np.float32, copy=True))
    if vocab == table.shape[0]:
        return table
    if vocab < table.shape[0]:
        return table[:vocab]
    extra = table[-1:].repeat(vocab - table.shape[0], 1)
    return torch.cat((table, extra), dim=0)
