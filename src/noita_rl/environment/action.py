# Copyright 2026 the Noita RL contributors.
"""Factorized combat action plus one workshop index."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from collections.abc import Mapping

NVEC = (3, 3, 24, 3, 2, 5, 5)
N_WORKSHOP = 299
HEADS = ("move", "vertical", "aim_angle", "aim_radius", "fire", "alt", "wand")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Action:
    """One decoded decision before it becomes a command line."""

    combat: npt.NDArray[np.int64]
    workshop: int

    @classmethod
    def from_mapping(cls, raw: Mapping[str, npt.NDArray[np.int64]]) -> Action:
        """Read the combat vector and workshop index from a step mapping."""
        combat = np.asarray(raw["combat"], dtype=np.int64).reshape(len(NVEC))
        workshop = np.asarray(raw["workshop"], dtype=np.int64).reshape(-1)
        index = int(workshop[0]) if workshop.size else 0
        return cls(combat=combat, workshop=index)
