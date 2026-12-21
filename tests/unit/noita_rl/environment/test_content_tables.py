# Copyright 2026 the Noita RL contributors.
"""Entity and spell tables carry grounded finite features."""

from __future__ import annotations

import numpy as np

from noita_rl.environment.content_tables import ENTITY_CONTENT, SPELL_CONTENT

_LIMIT = 10.0
_COVERAGE = 100


def test_tables_cover_grounded_archetypes_inside_bounds() -> None:
    """Known enemies, projectiles, pickups, and shop spells are not blank."""
    assert ENTITY_CONTENT.shape == (256, 12)
    assert SPELL_CONTENT.shape == (512, 16)
    assert ENTITY_CONTENT[1, 0] == np.float32(1.0)
    assert ENTITY_CONTENT[32, 1] == np.float32(1.0)
    assert ENTITY_CONTENT[33, 3] == np.float32(1.0)
    assert ENTITY_CONTENT[96, 2] == np.float32(1.0)
    assert SPELL_CONTENT[1, 0] == np.float32(1.0)
    assert SPELL_CONTENT[5, 12] == np.float32(1.0)
    assert SPELL_CONTENT[38, 13] > 0
    assert int(np.count_nonzero(ENTITY_CONTENT)) > _COVERAGE
    assert int(np.count_nonzero(SPELL_CONTENT)) > _COVERAGE
    assert np.isfinite(ENTITY_CONTENT).all()
    assert np.isfinite(SPELL_CONTENT).all()
    assert float(np.max(np.abs(ENTITY_CONTENT))) <= _LIMIT
    assert float(np.max(np.abs(SPELL_CONTENT))) <= _LIMIT
