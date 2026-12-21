# Copyright 2026 the Noita RL contributors.
"""Shared builders for evaluation unit tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from noita_rl.environment.episode_summary import EpisodeSummary
from noita_rl.evaluation.balanced_readiness import BalancedReadiness
from noita_rl.evaluation.episode_metrics import EpisodeMetrics
from noita_rl.evaluation.eval_suite import EvalSuite
from noita_rl.evaluation.held_scenario import HeldScenario
from noita_rl.tracker import Tracker

if TYPE_CHECKING:
    from pathlib import Path

    from noita_rl.evaluation.eval_episode import EvalEpisode, OutcomeName
    from noita_rl.evaluation.eval_result import EvalResult

_READY = BalancedReadiness()


def check(detail: str, *, condition: bool) -> None:
    """Raise ``AssertionError`` when ``condition`` is false."""
    if not condition:
        raise AssertionError(detail)


class MemoryTracker(Tracker):
    """Records metrics and artifact names without opening MLflow."""

    def __init__(self) -> None:
        """Start empty logs. The MLflow run is never opened."""
        self.metrics: list[tuple[dict[str, float], int]] = []
        self.artifacts: list[tuple[str, str | None]] = []
        self.run_id = ""
        self._active = False

    def on_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Remember one metrics write."""
        self.metrics.append((metrics, step))

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        """Remember one artifact file name."""
        self.artifacts.append((path.name, artifact_path))


def scenario(name: str, family: str, *, workshop: bool = False) -> HeldScenario:
    """Build a held-out scenario label."""
    return HeldScenario(name=name, family=family, workshop=workshop)


def score_summary(
    label: HeldScenario,
    outcome: OutcomeName,
    seed: int,
    episode: EpisodeSummary,
) -> EvalEpisode:
    """Score one custom summary."""
    return _READY.score(episode, label, (outcome, seed))


def desync_episode(length: int, desyncs: int) -> EvalEpisode:
    """Score a desync episode with the given step and desync counts."""
    episode = EpisodeSummary(
        episode_return=0.0,
        length=length,
        depth=0.0,
        kills=0,
        desyncs=desyncs,
        hp_frac=1.0,
        gold=0,
        wand_tier=0,
        lava_fire_death=False,
        hm1_reached=False,
    )
    return score_summary(scenario("locomotion", "locomotion"), "desync", 0, episode)


def scored(family: str, outcome: OutcomeName, seed: int) -> EvalEpisode:
    """Score a default one-step episode in ``family``."""
    return score_summary(scenario(family, family), outcome, seed, _origin())


def workshop_episode(
    family: str,
    outcome: OutcomeName,
    seed: int,
    *,
    reached: bool,
) -> EvalEpisode:
    """Score one workshop episode."""
    label = scenario(family, family, workshop=True)
    return score_summary(label, outcome, seed, _origin(hm1_reached=reached))


def workshop_batch(
    count: int,
    family: str,
    outcome: OutcomeName,
    *,
    reached: bool,
) -> list[EvalEpisode]:
    """Build workshop episodes with distinct seeds."""
    return [workshop_episode(family, outcome, index, reached=reached) for index in range(count)]


def lava_batch(count: int, start: int) -> list[EvalEpisode]:
    """Build hazard deaths caused by lava or fire."""
    label = scenario("hazards", "hazards")
    episode = _origin(lava_fire_death=True, hp_frac=0.0)
    return [score_summary(label, "death", start + index, episode) for index in range(count)]


def reached_batch(count: int, family: str, *, reached: bool) -> list[EvalEpisode]:
    """Build episodes with an explicit HM1 flag."""
    outcome: OutcomeName = "clear" if reached else "timeout"
    label = scenario(family, family)
    episode = _origin(hm1_reached=reached)
    return [score_summary(label, outcome, index, episode) for index in range(count)]


def aggregate(episodes: list[EvalEpisode], name: str = "held_out") -> EvalResult:
    """Aggregate episodes into a suite result."""
    metrics = EpisodeMetrics()
    pairs: list[tuple[HeldScenario, int]] = []
    for episode in episodes:
        metrics.add(episode)
        label = scenario(episode.scenario_name, episode.family, workshop=episode.workshop)
        pairs.append((label, episode.seed))
    return metrics.result(EvalSuite(name, pairs))


def batch(count: int, family: str, outcome: OutcomeName, start: int = 0) -> list[EvalEpisode]:
    """Build ``count`` episodes with distinct seeds."""
    return [scored(family, outcome, start + index) for index in range(count)]


def _origin(
    *,
    hp_frac: float = 1.0,
    lava_fire_death: bool = False,
    hm1_reached: bool = False,
) -> EpisodeSummary:
    return EpisodeSummary(
        episode_return=0.0,
        length=1,
        depth=0.0,
        kills=0,
        desyncs=0,
        hp_frac=hp_frac,
        gold=0,
        wand_tier=0,
        lava_fire_death=lava_fire_death,
        hm1_reached=hm1_reached,
    )
