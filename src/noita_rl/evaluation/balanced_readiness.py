# Copyright 2026 the Noita RL contributors.
"""BAL_min = min(normalized depth, normalized power)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from noita_rl.evaluation.eval_episode import EvalEpisode, OutcomeName

if TYPE_CHECKING:
    from noita_rl.environment.episode_summary import EpisodeSummary
    from noita_rl.evaluation.held_scenario import HeldScenario

DEPTH_PX = 4096.0
GOLD = 500.0
KILLS = 4.0
WANDS = 4.0
_ZERO = 0.0
_ONE = 1.0
_PARTS = 4.0


def _unit(value: float) -> float:
    if value < _ZERO:
        return _ZERO
    if value > _ONE:
        return _ONE
    return value


class BalancedReadiness:
    """Score one episode so a deep, weak dive cannot look successful."""

    def __init__(self) -> None:
        """Use the baked depth and power scales."""

    def normalized_depth(self, episode: EpisodeSummary) -> float:
        """Depth relative to the Mines-to-HM1 reference, clipped to ``[0, 1]``."""
        return _unit(episode.depth / DEPTH_PX)

    def normalized_power(self, episode: EpisodeSummary) -> float:
        """Mean of HP, gold, kills, and wand tier, each clipped to ``[0, 1]``."""
        health = _unit(episode.hp_frac)
        gold = _unit(episode.gold / GOLD)
        kills = _unit(episode.kills / KILLS)
        wands = _unit(episode.wand_tier / WANDS)
        return (health + gold + kills + wands) / _PARTS

    def compute(self, episode: EpisodeSummary) -> float:
        """Return ``min(normalized_depth, normalized_power)``."""
        return min(self.normalized_depth(episode), self.normalized_power(episode))

    def score(
        self,
        episode: EpisodeSummary,
        scenario: HeldScenario,
        observed: tuple[OutcomeName, int],
    ) -> EvalEpisode:
        """Attach ``scenario`` and ``(outcome, seed)`` to a scored episode."""
        outcome, seed = observed
        depth = self.normalized_depth(episode)
        power = self.normalized_power(episode)
        return EvalEpisode(
            episode_return=episode.episode_return,
            length=episode.length,
            depth=episode.depth,
            kills=episode.kills,
            desyncs=episode.desyncs,
            hp_frac=episode.hp_frac,
            gold=episode.gold,
            wand_tier=episode.wand_tier,
            lava_fire_death=episode.lava_fire_death,
            hm1_reached=episode.hm1_reached,
            outcome=outcome,
            scenario_name=scenario.name,
            family=scenario.family,
            seed=seed,
            workshop=scenario.workshop,
            bal_min=min(depth, power),
            normalized_depth=depth,
            normalized_power=power,
        )
