# Copyright 2026 the Noita RL contributors.
"""Read shapes and vocabularies from a Dict observation space."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

_ONE = 1


def require_dict(space: object) -> spaces.Dict:
    """
    Reject anything except a gymnasium Dict space.

    Args:
        space: Claimed observation space.

    Returns:
        The same space, typed as ``Dict``.

    Raises:
        TypeError: ``space`` is not a Dict.

    """
    if not isinstance(space, spaces.Dict):
        message = "observation space must be a Dict"
        raise TypeError(message)
    return space


def require_box(space: spaces.Dict, key: str) -> spaces.Box:
    """
    Return one Box leaf.

    Args:
        space: Dict observation space.
        key: Leaf name.

    Returns:
        The Box stored at ``key``.

    Raises:
        TypeError: The leaf is missing or is not a Box.

    """
    item = space.spaces.get(key)
    if not isinstance(item, spaces.Box):
        message = f"{key} must be a Box"
        raise TypeError(message)
    return item


def box_shape(space: spaces.Dict, key: str) -> tuple[int, ...]:
    """
    Return the unbatched shape of one Box.

    Args:
        space: Dict observation space.
        key: Leaf name.

    Returns:
        Shape tuple from the space, not from a sample.

    """
    return tuple(int(dim) for dim in require_box(space, key).shape)


def vocab_size(space: spaces.Dict, key: str) -> int:
    """
    Return ``max(high) + 1`` for a discrete-valued Box.

    Args:
        space: Dict observation space.
        key: Integer Box name.

    Returns:
        Embedding vocabulary size.

    """
    high = require_box(space, key).high
    if isinstance(high, np.ndarray):
        return int(np.max(np.asarray(high, dtype=np.int64))) + _ONE
    return int(high) + _ONE
