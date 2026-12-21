# Copyright 2026 the Noita RL contributors.
"""Static [24, 6] material properties. They are not stored in the packet."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

_ROWS: tuple[tuple[float, float, float, float, float, float], ...] = (
    (0, 0.0, 0, 0, 0.0, 0),
    (1, 0.25, 0, 0.3, 0.0, 0),
    (1, 0.50, 0, 0, 0.0, 0),
    (1, 0.85, 0, 0, 0.0, 0),
    (1, 1.00, 0, 0, 0.1, 0),
    (0, 0.0, 1, 0, 0.0, 0),
    (0, 0.0, 1, 0, 0.0, 0),
    (0, 0.0, 1, 1.0, 0.0, 0),
    (0, 0.0, 1, 0, 0.0, 0.1),
    (0, 0.0, 1, 0, 0.4, 0),
    (0, 0.0, 1, 0, 0.6, 0),
    (0, 0.0, 1, 0, 1.0, 0),
    (0, 0.0, 1, 1.0, 1.0, 0),
    (0, 0.0, 0, 1.0, 0.8, 0),
    (0, 0.0, 1, 0, 0.0, 1.0),
    (0, 0.0, 1, 0, 0.0, -1.0),
    (0, 0.0, 1, 0, 0.0, 0.5),
    (0, 0.0, 1, 0, 0.0, -0.5),
    (0, 0.0, 0, 0.5, 0.5, 0),
    (1, 0.1, 0, 0, 0.0, -0.2),
    (0, 0.0, 0, 0, 0.0, -0.8),
    (0, 0.0, 1, 0, 0.7, 0.3),
    (1, 0.5, 0, 0, 0.0, 0),
    (0, 0.0, 1, 0, 0.1, 0),
)

MATERIAL_PROPERTIES: npt.NDArray[np.float32] = np.asarray(_ROWS, dtype=np.float32)
MATERIAL_PROPERTIES.setflags(write=False)
