# Copyright 2026 the Noita RL contributors.
"""Uniform legal actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from noita_rl.agent.action_mask import ActionMask, read_action_mask
from noita_rl.agent.agent import Agent

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from noita_rl.settings import AgentSettings

_MIN_STEPS = 0
_HEADS = ("move", "vertical", "aim_angle", "aim_radius", "fire", "alt", "wand")


class RandomAgent(Agent):
    """Sample each head uniformly from its legal actions."""

    def __init__(self, settings: AgentSettings, seed: int = 0) -> None:
        """
        Store the workshop width and the generator seed.

        Args:
            settings: Supplies ``workshop_actions``.
            seed: Numpy generator seed.

        """
        self._workshop_actions = settings.workshop_actions
        self._seed = seed
        self._rng = np.random.default_rng(seed)

    def learn(self, total_steps: int) -> None:
        """
        Ignore training. The baseline does not update.

        Args:
            total_steps: Unused step budget. Negative values are rejected.

        Raises:
            ValueError: ``total_steps`` is negative.

        """
        if total_steps < _MIN_STEPS:
            message = "total_steps must be non-negative"
            raise ValueError(message)

    def predict(
        self,
        observation: Mapping[str, npt.NDArray[np.generic]],
        mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
        *,
        deterministic: bool = False,
        action_mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
    ) -> tuple[Mapping[str, npt.NDArray[np.int64]], npt.NDArray[np.float32]]:
        """
        Sample a legal combat vector and a legal workshop op.

        Args:
            observation: Unused. The mask is sufficient.
            mask: Positional legality mask.
            deterministic: Pick the first legal index of each head.
            action_mask: Keyword legality mask. Wins over ``mask``.

        Returns:
            The action mapping and an empty hidden state.

        """
        del observation
        legal = read_action_mask(
            action_mask if action_mask is not None else mask,
            workshop_actions=self._workshop_actions,
        )
        combat = np.array(
            [self._pick(_column(legal, name), deterministic=deterministic) for name in _HEADS],
        )
        workshop = np.array(self._pick(legal.workshop, deterministic=deterministic), dtype=np.int64)
        hidden = np.zeros(0, dtype=np.float32)
        return {"combat": combat.astype(np.int64), "workshop": workshop}, hidden

    def save(self, path: Path) -> None:
        """
        Write the seed.

        Args:
            path: Destination text file.

        """
        path.write_text(f"{self._seed}\n", encoding="utf-8")

    def load(self, path: Path) -> None:
        """
        Restore the seed and restart the generator.

        Args:
            path: File written by ``save``.

        """
        self._seed = int(path.read_text(encoding="utf-8").strip())
        self._rng = np.random.default_rng(self._seed)

    def _pick(self, mask: npt.NDArray[np.bool_], *, deterministic: bool) -> int:
        legal = np.flatnonzero(mask)
        if deterministic:
            return int(legal[0])
        return int(self._rng.choice(legal))


def _column(mask: ActionMask, name: str) -> npt.NDArray[np.bool_]:
    columns = {
        "move": mask.move,
        "vertical": mask.vertical,
        "aim_angle": mask.aim_angle,
        "aim_radius": mask.aim_radius,
        "fire": mask.fire,
        "alt": mask.alt,
        "wand": mask.wand,
    }
    return columns[name]
