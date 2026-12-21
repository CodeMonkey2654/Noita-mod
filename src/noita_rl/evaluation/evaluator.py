# Copyright 2026 the Noita RL contributors.
"""Roll a frozen suite and record the result."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from noita_rl.environment.episode_summary import EpisodeSummary
from noita_rl.evaluation.balanced_readiness import BalancedReadiness
from noita_rl.evaluation.episode_metrics import EpisodeMetrics
from noita_rl.evaluation.eval_suite import EvalSuite
from noita_rl.evaluation.held_scenario import HeldScenario
from noita_rl.evaluation.video_recorder import VideoRecorder

if TYPE_CHECKING:
    from collections.abc import Mapping

    from noita_rl.agent.agent import Agent
    from noita_rl.environment.environment import Environment
    from noita_rl.evaluation.eval_episode import OutcomeName
    from noita_rl.evaluation.eval_result import EvalResult
    from noita_rl.settings import EvaluationSettings
    from noita_rl.tracker import Tracker

_MAX_STEPS = 5000
_EVAL_STEP = 0


def _as_info(raw: object) -> Mapping[str, object]:
    if not isinstance(raw, dict):
        message = "step info must be a dict"
        raise TypeError(message)
    return raw


def _outcome(info: Mapping[str, object]) -> OutcomeName:
    value = info.get("outcome")
    if value == "death":
        return "death"
    if value == "clear":
        return "clear"
    if value == "timeout":
        return "timeout"
    if value == "desync":
        return "desync"
    message = "info outcome must be death, clear, timeout, or desync"
    raise ValueError(message)


def _mask(info: Mapping[str, object]) -> Mapping[str, npt.NDArray[np.bool_]]:
    raw = info.get("action_mask")
    if not isinstance(raw, dict) or not raw:
        message = "info must include an action mask"
        raise TypeError(message)
    mask: dict[str, npt.NDArray[np.bool_]] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, np.ndarray):
            message = "action mask entries must be named arrays"
            raise TypeError(message)
        mask[key] = value
    return mask


def _scenario_name(info: Mapping[str, object]) -> str:
    value = info.get("scenario_name")
    if not isinstance(value, str) or value == "":
        message = "info scenario_name must be a non-empty string"
        raise ValueError(message)
    return value


def _check_name(info: Mapping[str, object], expected: str) -> None:
    value = info.get("scenario_name")
    if value is None:
        return
    if value != expected:
        message = "info scenario_name does not match the suite"
        raise ValueError(message)


def _act(
    agent: Agent,
    observation: Mapping[str, npt.NDArray[np.generic]],
    mask: Mapping[str, npt.NDArray[np.bool_]],
) -> Mapping[str, npt.NDArray[np.int64]]:
    action, _state = agent.predict(observation, deterministic=True, action_mask=mask)
    return action


def _read_episode(payload: Mapping[str, object]) -> EpisodeSummary:
    return EpisodeSummary(
        episode_return=_real(payload, "episode_return"),
        length=_whole(payload, "length"),
        depth=_real(payload, "depth"),
        kills=_whole(payload, "kills"),
        desyncs=_whole(payload, "desyncs"),
        hp_frac=_real(payload, "hp_frac"),
        gold=_whole(payload, "gold"),
        wand_tier=_whole(payload, "wand_tier"),
        lava_fire_death=_flag(payload, "lava_fire_death"),
        hm1_reached=_flag(payload, "hm1_reached"),
    )


def _required(payload: Mapping[str, object], key: str) -> object:
    if key not in payload:
        message = f"episode summary missing {key}"
        raise KeyError(message)
    return payload[key]


def _real(payload: Mapping[str, object], key: str) -> float:
    value = _required(payload, key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        message = f"{key} must be a real number"
        raise TypeError(message)
    return float(value)


def _whole(payload: Mapping[str, object], key: str) -> int:
    value = _required(payload, key)
    if isinstance(value, bool) or not isinstance(value, int):
        message = f"{key} must be an int"
        raise TypeError(message)
    return value


def _flag(payload: Mapping[str, object], key: str) -> bool:
    value = _required(payload, key)
    if not isinstance(value, bool):
        message = f"{key} must be a bool"
        raise TypeError(message)
    return value


def _payload(result: EvalResult) -> str:
    episodes = [
        {
            "scenario": episode.scenario_name,
            "family": episode.family,
            "seed": episode.seed,
            "outcome": episode.outcome,
            "return": episode.episode_return,
            "depth": episode.depth,
            "bal_min": episode.bal_min,
            "desyncs": episode.desyncs,
        }
        for episode in result.episodes
    ]
    body: dict[str, object] = {
        "suite": result.suite_name,
        "version": result.suite_version,
        "desync_per_1k": result.desync_per_1k,
        "bal_min": result.bal_min.mean,
        "episodes": episodes,
    }
    return json.dumps(body, indent=2, sort_keys=True) + "\n"


class Evaluator:
    """Run a deterministic held-out suite for one checkpoint."""

    def __init__(self, settings: EvaluationSettings, tracker: Tracker) -> None:
        """Store the settings and the tracker that records the run."""
        if not isinstance(settings.suite, str) or settings.suite == "":
            message = "evaluation suite name must be a non-empty string"
            raise ValueError(message)
        episodes = settings.episodes
        if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
            message = "evaluation episodes must be an int of at least 1"
            raise ValueError(message)
        if not isinstance(settings.video, bool):
            message = "evaluation video must be a bool"
            raise TypeError(message)
        seed = settings.seed
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            message = "evaluation seed must be a non-negative int"
            raise ValueError(message)
        self.settings = settings
        self.tracker = tracker
        self._readiness = BalancedReadiness()

    def run(
        self,
        agent: Agent,
        env: Environment,
        suite: EvalSuite | None = None,
    ) -> EvalResult:
        """Evaluate ``suite``, or replay the env scenario when it is omitted."""
        if suite is not None and suite.name != self.settings.suite:
            message = "suite name does not match evaluation settings"
            raise ValueError(message)
        if self.settings.video:
            with tempfile.TemporaryDirectory(prefix="noita-eval-") as directory:
                recorder = VideoRecorder(Path(directory), self.tracker)
                result = self._execute(agent, env, suite, recorder)
                recorder.finish()
                return result
        return self._execute(agent, env, suite, None)

    def _execute(
        self,
        agent: Agent,
        env: Environment,
        suite: EvalSuite | None,
        recorder: VideoRecorder | None,
    ) -> EvalResult:
        metrics = EpisodeMetrics()
        played: list[tuple[HeldScenario, int]] = []

        def roll(scenario: HeldScenario | None, seed: int) -> None:
            options = None if scenario is None else {"scenario": scenario}
            observation, info = env.reset(seed=seed, options=options)
            terminated = False
            truncated = False
            steps = 0
            while not terminated and not truncated:
                if steps >= _MAX_STEPS:
                    message = "evaluation episode exceeded the step cap"
                    raise RuntimeError(message)
                action = _act(agent, observation, _mask(_as_info(info)))
                observation, _reward, terminated, truncated, info = env.step(action)
                self._record_frame(env, recorder)
                steps += 1
            parsed = _as_info(info)
            raw = parsed.get("episode")
            if not isinstance(raw, dict):
                message = "terminal info must include an episode summary"
                raise TypeError(message)
            label = scenario
            if label is None:
                name = _scenario_name(parsed)
                label = HeldScenario(name=name, family=name)
            else:
                _check_name(parsed, label.name)
            scored = self._readiness.score(
                _read_episode(raw),
                label,
                (_outcome(parsed), seed),
            )
            metrics.add(scored)
            played.append((label, seed))

        if suite is None:
            for index in range(self.settings.episodes):
                roll(None, self.settings.seed + index)
            chosen = EvalSuite(self.settings.suite, played)
        else:
            for scenario, seed in suite.pairs:
                roll(scenario, seed)
            chosen = suite
        result = metrics.result(chosen)
        self._log(result)
        return result

    def _record_frame(self, env: Environment, recorder: VideoRecorder | None) -> None:
        if recorder is None:
            return
        frame = env.render()
        if frame is None:
            message = "video was requested but render() returned nothing"
            raise RuntimeError(message)
        recorder.add(frame)

    def _log(self, result: EvalResult) -> None:
        self.tracker.on_metrics(
            {
                "eval/bal_min": result.bal_min.mean,
                "eval/normalized_depth": result.normalized_depth.mean,
                "eval/normalized_power": result.normalized_power.mean,
                "eval/episode_return": result.episode_return.mean,
                "eval/depth": result.depth.mean,
                "eval/desync_per_1k": result.desync_per_1k,
                "eval/episodes": float(len(result.episodes)),
            },
            _EVAL_STEP,
        )
        with tempfile.TemporaryDirectory(prefix="noita-eval-result-") as directory:
            path = Path(directory) / "eval_result.json"
            path.write_text(_payload(result), encoding="utf-8")
            self.tracker.log_artifact(path, "eval")
