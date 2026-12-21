# Copyright 2026 the Noita RL contributors.
"""Legal indexes for each action head."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from noita_rl.environment.action import HEADS


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ActionMask:
    """Boolean masks. True means the index may be sent."""

    move: npt.NDArray[np.bool_]
    vertical: npt.NDArray[np.bool_]
    aim_angle: npt.NDArray[np.bool_]
    aim_radius: npt.NDArray[np.bool_]
    fire: npt.NDArray[np.bool_]
    alt: npt.NDArray[np.bool_]
    wand: npt.NDArray[np.bool_]
    workshop: npt.NDArray[np.bool_]

    def mapping(self) -> dict[str, npt.NDArray[np.bool_]]:
        """Return the mask as the dict evaluation already reads."""
        return {name: getattr(self, name) for name in (*HEADS, "workshop")}

    def allows(self, name: str, index: int) -> bool:
        """Return whether one head index is legal."""
        row = getattr(self, name)
        if not isinstance(row, np.ndarray):
            return False
        return 0 <= index < int(row.size) and bool(row[index])
