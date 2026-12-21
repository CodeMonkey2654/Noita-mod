# Copyright 2026 the Noita RL contributors.
"""Evaluator rollouts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from tests.unit.noita_rl.evaluation.cases import MemoryTracker, check

from noita_rl.agent.agent import Agent
from noita_rl.environment.environment import Environment
from noita_rl.evaluation.eval_suite import EvalSuite
from noita_rl.evaluation.evaluator import Evaluator
from noita_rl.evaluation.held_scenario import HeldScenario
from noita_rl.settings import EvaluationSettings

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

_MASK: dict[str, npt.NDArray[np.bool_]] = {"move": np.ones(1, dtype=np.bool_)}
_COUNT = 2
_FIRST = 4
_TIER = 2
_SUMMARY: dict[str, object] = {
    "episode_return": 1.5,
    "length": 1,
    "depth": 128.0,
    "kills": 1,
    "desyncs": 0,
    "hp_frac": 1.0,
    "gold": 10,
    "wand_tier": _TIER,
    "lava_fire_death": True,
    "hm1_reached": False,
}


class _Env(Environment):
    """One-step environment with a fixed terminal summary."""

    def __init__(self, *, frames: bool = False, forever: bool = False) -> None:
        self.frames = frames
        self.forever = forever
        self.seeds: list[int] = []

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, object] | None = None,
    ) -> tuple[dict[str, npt.NDArray[np.generic]], dict[str, object]]:
        del options
        self.seeds.append(0 if seed is None else seed)
        return {}, self._record("")

    def step(
        self,
        action: Mapping[str, npt.NDArray[np.int64]],
    ) -> tuple[dict[str, npt.NDArray[np.generic]], float, bool, bool, dict[str, object]]:
        del action
        done = not self.forever
        return {}, 0.0, done, False, self._record("clear" if done else "")

    def render(self) -> npt.NDArray[np.uint8] | None:
        if not self.frames:
            return None
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def _record(self, outcome: str) -> dict[str, object]:
        episode = _SUMMARY if outcome else None
        return {
            "outcome": outcome,
            "episode": episode,
            "action_mask": _MASK,
            "scenario_name": "locomotion",
        }


class _KeywordAgent(Agent):
    def __init__(self) -> None:
        self.calls = 0

    def learn(self, total_steps: int) -> None:
        del total_steps

    def save(self, path: Path) -> None:
        del path

    def load(self, path: Path) -> None:
        del path

    def predict(
        self,
        observation: Mapping[str, npt.NDArray[np.generic]],
        mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
        *,
        deterministic: bool = False,
        action_mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
    ) -> tuple[Mapping[str, npt.NDArray[np.int64]], npt.NDArray[np.float32]]:
        del observation, mask
        check("expected", condition=(deterministic))
        check("expected", condition=(action_mask is not None))
        self.calls += 1
        action = {"combat": np.zeros(1, dtype=np.int64), "workshop": np.zeros((), dtype=np.int64)}
        return action, np.zeros(1, dtype=np.float32)


class _PositionalAgent(Agent):
    def learn(self, total_steps: int) -> None:
        del total_steps

    def save(self, path: Path) -> None:
        del path

    def load(self, path: Path) -> None:
        del path

    def predict(
        self,
        observation: Mapping[str, npt.NDArray[np.generic]],
        mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
        *,
        deterministic: bool = False,
        action_mask: Mapping[str, npt.NDArray[np.bool_]] | None = None,
    ) -> tuple[Mapping[str, npt.NDArray[np.int64]], npt.NDArray[np.float32]]:
        del observation, deterministic
        check("expected", condition=(action_mask is not None or mask is not None))
        action = {"combat": np.zeros(1, dtype=np.int64), "workshop": np.zeros((), dtype=np.int64)}
        return action, np.zeros(1, dtype=np.float32)


class TestEvaluator:
    """Deterministic suite rollouts and the video side effect."""

    def test_same_suite_is_deterministic(self) -> None:
        """Two runs of one suite and agent match."""
        suite = EvalSuite("held_out", [(HeldScenario(name="locomotion", family="locomotion"), 3)])
        settings = EvaluationSettings()
        first = Evaluator(settings, MemoryTracker()).run(_KeywordAgent(), _Env(), suite)
        second = Evaluator(settings, MemoryTracker()).run(_KeywordAgent(), _Env(), suite)
        check("expected", condition=(first == second))
        check("expected", condition=(first.episodes[0].outcome == "clear"))
        check("expected", condition=(first.episodes[0].lava_fire_death))
        check("expected", condition=(first.episodes[0].wand_tier == _TIER))
        check("expected", condition=(first.suite_version == suite.version))

    def test_suite_name_must_match_settings(self) -> None:
        """The configured suite name is the one that runs."""
        suite = EvalSuite("other", [(HeldScenario(name="locomotion", family="locomotion"), 0)])
        with pytest.raises(ValueError, match="suite name"):
            Evaluator(EvaluationSettings(), MemoryTracker()).run(_KeywordAgent(), _Env(), suite)

    def test_positional_mask_agent(self) -> None:
        """RandomAgent's positional mask argument is accepted."""
        suite = EvalSuite("held_out", [(HeldScenario(name="locomotion", family="locomotion"), 1)])
        result = Evaluator(EvaluationSettings(), MemoryTracker()).run(
            _PositionalAgent(),
            _Env(),
            suite,
        )
        check("expected", condition=(result.episodes[0].seed == 1))

    def test_video_logs_frames(self) -> None:
        """Requested video writes PNG frames through the tracker."""
        tracker = MemoryTracker()
        suite = EvalSuite("held_out", [(HeldScenario(name="locomotion", family="locomotion"), 0)])
        Evaluator(EvaluationSettings(video=True), tracker).run(
            _KeywordAgent(),
            _Env(frames=True),
            suite,
        )
        names = [name for name, _artifact in tracker.artifacts]
        check("expected", condition=("manifest.json" in names))
        check("expected", condition=(any(name.endswith(".png") for name in names)))

    def test_stuck_episode_stops(self) -> None:
        """A non-terminal env cannot hang evaluation."""
        suite = EvalSuite("held_out", [(HeldScenario(name="locomotion", family="locomotion"), 0)])
        with pytest.raises(RuntimeError, match="step cap"):
            Evaluator(EvaluationSettings(), MemoryTracker()).run(
                _KeywordAgent(),
                _Env(forever=True),
                suite,
            )

    def test_omitted_suite_uses_settings_seeds(self) -> None:
        """Worker can call run(agent, env) and still get a frozen result."""
        env = _Env()
        settings = EvaluationSettings(episodes=_COUNT, seed=_FIRST)
        result = Evaluator(settings, MemoryTracker()).run(_KeywordAgent(), env)
        check("expected", condition=(env.seeds == [_FIRST, _FIRST + 1]))
        check("expected", condition=(len(result.episodes) == _COUNT))
