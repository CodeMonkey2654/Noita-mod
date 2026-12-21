# Copyright 2026 the Noita RL contributors.
"""Policy interface shared by PPO and the baselines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import numpy as np
    import numpy.typing as npt


class Agent(ABC):
    """
    Learn, act, and persist.

    ``predict`` matches the evaluation caller: an observation mapping, an
    optional positional mask, and the keyword ``action_mask``. The return is
    the action mapping plus the recurrent state. Evaluation reads the mapping.
    """

    @abstractmethod
    def learn(self, total_steps: int) -> None:
        """
        Train for a number of environment steps.

        Args:
            total_steps: Steps across the vector of environments.

        """

    @abstractmethod
    def predict(
        self,
        observation: Mapping[str, npt.NDArray[np.generic]],
        mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
        *,
        deterministic: bool = False,
        action_mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
    ) -> tuple[Mapping[str, npt.NDArray[np.int64]], npt.NDArray[np.float32]]:
        """
        Choose one combat action and one workshop action.

        Args:
            observation: Single-environment observation.
            mask: Positional legality mask accepted by older callers.
            deterministic: Take the mode instead of sampling.
            action_mask: Keyword legality mask used by evaluation.

        Returns:
            Action mapping (``combat``, ``workshop``) and the hidden state.

        """

    @abstractmethod
    def save(self, path: Path) -> None:
        """
        Write a checkpoint.

        Args:
            path: Destination file.

        """

    @abstractmethod
    def load(self, path: Path) -> None:
        """
        Restore a checkpoint.

        Args:
            path: File written by ``save``.

        """
