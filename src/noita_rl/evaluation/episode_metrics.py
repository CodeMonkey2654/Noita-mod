# Copyright 2026 the Noita RL contributors.
"""Collect scored episodes and aggregate them."""

from __future__ import annotations

from typing import TYPE_CHECKING

from noita_rl.evaluation.breakdown import Breakdown
from noita_rl.evaluation.eval_result import EvalResult
from noita_rl.evaluation.rate_card import RateCard
from noita_rl.evaluation.statistics import Statistics

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from noita_rl.evaluation.eval_episode import EvalEpisode
    from noita_rl.evaluation.eval_suite import EvalSuite

_PER_1K = 1000.0
_CLEAR = "clear"
_REACH = frozenset({"locomotion", "hazards"})
_HAZARDS = "hazards"
_DIGGING = "digging"
_COMBAT = "combat"
_CHUNKS = "mines_chunks"
_MINES = "mines"
_STAGE = {
    "locomotion": "1",
    "hazards": "1",
    "digging": "2",
    "combat": "2",
    "mines_chunks": "3",
    "mines": "4",
}


def _bits(episodes: Sequence[EvalEpisode], hit: Callable[[EvalEpisode], bool]) -> Statistics | None:
    if not episodes:
        return None
    successes = sum(1 for episode in episodes if hit(episode))
    return Statistics.proportion(successes, len(episodes))


def _groups(
    episodes: Sequence[EvalEpisode],
    key: Callable[[EvalEpisode], str],
) -> tuple[Breakdown, ...]:
    buckets: dict[str, list[EvalEpisode]] = {}
    for episode in episodes:
        buckets.setdefault(key(episode), []).append(episode)
    rows: list[Breakdown] = []
    for name in sorted(buckets):
        group = buckets[name]
        rows.append(
            Breakdown(
                key=name,
                episodes=len(group),
                clear_rate=Statistics.proportion(
                    sum(1 for episode in group if episode.outcome == _CLEAR),
                    len(group),
                ),
                bal_min=Statistics([episode.bal_min for episode in group]),
            ),
        )
    return tuple(rows)


class EpisodeMetrics:
    """Accumulator of scored episodes."""

    def __init__(self) -> None:
        """Start an empty accumulator."""
        self._episodes: list[EvalEpisode] = []
        self._sealed = False

    def add(self, episode: EvalEpisode) -> None:
        """Keep one scored episode."""
        if self._sealed:
            message = "metrics are already sealed"
            raise RuntimeError(message)
        self._episodes.append(episode)

    def result(self, suite: EvalSuite) -> EvalResult:
        """Seal the accumulator and aggregate ``suite``."""
        if self._sealed:
            message = "metrics are already sealed"
            raise RuntimeError(message)
        if not self._episodes:
            message = "metrics require at least one episode"
            raise ValueError(message)
        self._sealed = True
        episodes = tuple(self._episodes)
        steps = sum(episode.length for episode in episodes)
        desyncs = sum(episode.desyncs for episode in episodes)
        return EvalResult(
            suite_name=suite.name,
            suite_version=suite.version,
            episodes=episodes,
            bal_min=Statistics([episode.bal_min for episode in episodes]),
            normalized_depth=Statistics([episode.normalized_depth for episode in episodes]),
            normalized_power=Statistics([episode.normalized_power for episode in episodes]),
            episode_return=Statistics([episode.episode_return for episode in episodes]),
            depth=Statistics([episode.depth for episode in episodes]),
            desync_per_1k=_PER_1K * desyncs / steps,
            rates=_rates(episodes),
            by_scenario=_groups(episodes, lambda episode: episode.scenario_name),
            by_stage=_groups(episodes, lambda episode: _STAGE.get(episode.family, "unknown")),
        )


def _rates(episodes: Sequence[EvalEpisode]) -> RateCard:
    reach = [episode for episode in episodes if episode.family in _REACH]
    hazards = [episode for episode in episodes if episode.family == _HAZARDS]
    digging = [episode for episode in episodes if episode.family == _DIGGING]
    combat = [episode for episode in episodes if episode.family == _COMBAT]
    chunks = [episode for episode in episodes if episode.family == _CHUNKS]
    mines = [episode for episode in episodes if episode.family == _MINES]
    workshop = [episode for episode in episodes if episode.workshop]
    return RateCard(
        reach_rate=_bits(reach, lambda episode: episode.outcome == _CLEAR),
        lava_fire_death_rate=_bits(hazards, lambda episode: episode.lava_fire_death),
        digging_clear_rate=_bits(digging, lambda episode: episode.outcome == _CLEAR),
        combat_win_rate=_bits(combat, lambda episode: episode.outcome == _CLEAR),
        hm1_reach_rate=_bits(chunks, lambda episode: episode.hm1_reached),
        mines_hm1_reach_rate=_bits(mines, lambda episode: episode.hm1_reached),
        workshop_completion_rate=_bits(workshop, lambda episode: episode.outcome == _CLEAR),
    )
