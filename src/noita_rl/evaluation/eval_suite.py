# Copyright 2026 the Noita RL contributors.
"""Frozen, versioned list of held-out (scenario, seed) pairs."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from noita_rl.evaluation.held_scenario import HeldScenario


def _version(name: str, pairs: tuple[tuple[HeldScenario, int], ...]) -> str:
    lines = [name]
    for scenario, seed in pairs:
        flag = "1" if scenario.workshop else "0"
        lines.append(f"{scenario.name}|{scenario.family}|{scenario.blueprint}|{seed}|{flag}")
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    return digest[:16]


@dataclass(frozen=True, slots=True)
class EvalSuite:
    """Held-out pairs. The version changes when the pairs change."""

    name: str
    pairs: tuple[tuple[HeldScenario, int], ...]
    version: str

    def __init__(self, name: str, pairs: Sequence[tuple[HeldScenario, int]]) -> None:
        """Freeze ``pairs`` and stamp a content version."""
        frozen = tuple(pairs)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "pairs", frozen)
        object.__setattr__(self, "version", _version(name, frozen))
        self._validate()

    def _validate(self) -> None:
        if self.name == "":
            message = "suite name must be non-empty"
            raise ValueError(message)
        if not self.pairs:
            message = "suite must contain at least one pair"
            raise ValueError(message)
        seen: set[tuple[str, int]] = set()
        for scenario, seed in self.pairs:
            if scenario.name == "" or scenario.family == "":
                message = "scenario name and family must be non-empty"
                raise ValueError(message)
            if not isinstance(scenario.workshop, bool):
                message = "scenario workshop must be a bool"
                raise TypeError(message)
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                message = "seed must be a non-negative int"
                raise ValueError(message)
            key = (scenario.name, seed)
            if key in seen:
                message = f"duplicate held-out pair {scenario.name} seed {seed}"
                raise ValueError(message)
            seen.add(key)
