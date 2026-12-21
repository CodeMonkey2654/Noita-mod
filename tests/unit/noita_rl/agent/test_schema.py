# Copyright 2026 the Noita RL contributors.
"""Observation-space readers."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces

from noita_rl.agent.schema import box_shape, require_dict, vocab_size

from .support import actor_space, same

_FINE = (64, 64)
_MACRO = (2, 32, 32)
_PLAYER = (64,)
_ENTITIES = (64, 24)
_SPELLS = (4, 26)
_CLASSES = 24
_SPELL_VOCAB = 512


class TestSchema:
    """The actor space matches the locked observation contract."""

    def test_real_space_shapes_and_vocabs(self) -> None:
        """Grids, entities, spells, and the player vector have the locked sizes."""
        space = actor_space()
        same(box_shape(space, "grid_fine"), _FINE)
        same(box_shape(space, "grid_macro"), _MACRO)
        same(box_shape(space, "entities"), _ENTITIES)
        same(box_shape(space, "entity_grid_pos"), (64, 2))
        same(box_shape(space, "player"), _PLAYER)
        same(box_shape(space, "wand_spells"), _SPELLS)
        same(vocab_size(space, "grid_fine"), _CLASSES)
        same(vocab_size(space, "wand_spells"), _SPELL_VOCAB)
        same(vocab_size(space, "entity_type"), 256)

    def test_require_dict_rejects_a_box(self) -> None:
        """A non-Dict space is rejected."""
        with pytest.raises(TypeError):
            require_dict(spaces.Box(0, 1, (4,), dtype=np.float32))
