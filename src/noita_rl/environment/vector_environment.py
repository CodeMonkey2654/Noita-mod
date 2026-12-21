# Copyright 2026 the Noita RL contributors.
"""Batch concrete environments. The observation space stays unbatched."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from noita_rl.environment.action import NVEC
from noita_rl.environment.observation import KEYS

_PACKED = len(NVEC) + 1

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from noita_rl.environment.environment import Environment


class VectorEnvironment:
    """Step several environments with one batched action mapping."""

    def __init__(self, environments: Sequence[Environment]) -> None:
        """Store environments that were already constructed."""
        if not environments:
            message = "VectorEnvironment needs at least one environment"
            raise ValueError(message)
        self.environments = list(environments)
        self.n_envs = len(self.environments)
        self.observation_space = environments[0].observation_space
        self.action_space = environments[0].action_space

    def reset(
        self,
        *,
        seed: int | None = None,
    ) -> tuple[dict[str, npt.NDArray[np.generic]], list[dict[str, object]]]:
        """Reset every environment and stack the observations."""
        observations = []
        infos: list[dict[str, object]] = []
        for index, env in enumerate(self.environments):
            env_seed = None if seed is None else seed + index
            observation, info = env.reset(seed=env_seed)
            observations.append(observation)
            infos.append(info)
        return _stack(observations), infos

    def step(
        self,
        action: npt.NDArray[np.int64],
    ) -> tuple[
        dict[str, npt.NDArray[np.generic]],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
        list[dict[str, object]],
    ]:
        """Step each environment with one packed combat-and-workshop row."""
        packed = np.asarray(action, dtype=np.int64)
        if packed.shape != (self.n_envs, _PACKED):
            message = f"action must have shape ({self.n_envs}, {_PACKED})"
            raise ValueError(message)
        observations = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        infos: list[dict[str, object]] = []
        for index, env in enumerate(self.environments):
            row = packed[index]
            observation, reward, done, cut, info = env.step(
                {"combat": row[: len(NVEC)], "workshop": row[len(NVEC) :]},
            )
            observations.append(observation)
            rewards.append(reward)
            terminated.append(done)
            truncated.append(cut)
            infos.append(info)
        return (
            _stack(observations),
            np.asarray(rewards, dtype=np.float64),
            np.asarray(terminated, dtype=np.bool_),
            np.asarray(truncated, dtype=np.bool_),
            infos,
        )

    def close(self) -> None:
        """Close every environment."""
        for env in self.environments:
            env.close()


def _stack(
    observations: Sequence[Mapping[str, npt.NDArray[np.generic]]],
) -> dict[str, npt.NDArray[np.generic]]:
    return {key: np.stack([item[key] for item in observations]) for key in KEYS}
