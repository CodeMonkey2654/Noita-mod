# Copyright 2026 the Noita RL contributors.
"""BAL_min min semantics."""

from __future__ import annotations

import pytest
from tests.unit.noita_rl.evaluation.cases import check

from noita_rl.environment.episode_summary import EpisodeSummary
from noita_rl.evaluation.balanced_readiness import DEPTH_PX, GOLD, KILLS, WANDS, BalancedReadiness

_FULL = 1.0


def _episode(
    *,
    depth: float = 0.0,
    hp_frac: float = 1.0,
    gold: int = 0,
    kills: int = 0,
    wand_tier: int = 0,
) -> EpisodeSummary:
    return EpisodeSummary(
        episode_return=0.0,
        length=1,
        depth=depth,
        kills=kills,
        desyncs=0,
        hp_frac=hp_frac,
        gold=gold,
        wand_tier=wand_tier,
        lava_fire_death=False,
        hm1_reached=False,
    )


class TestBalancedReadiness:
    """Min(normalized depth, normalized power)."""

    def test_min_picks_the_weaker_axis(self) -> None:
        """A full-depth episode with no power is not ready."""
        readiness = BalancedReadiness()
        deep = _episode(depth=DEPTH_PX, hp_frac=0.0)
        check("expected", condition=(readiness.normalized_depth(deep) == _FULL))
        check("expected", condition=(readiness.compute(deep) == readiness.normalized_power(deep)))
        ready = _episode(
            depth=DEPTH_PX,
            hp_frac=_FULL,
            gold=int(GOLD),
            kills=int(KILLS),
            wand_tier=int(WANDS),
        )
        check("expected", condition=(readiness.compute(ready) == _FULL))

    def test_excess_inputs_clamp_to_one(self) -> None:
        """Depth, gold, kills, and wand tier above the reference stay at 1."""
        readiness = BalancedReadiness()
        episode = _episode(
            depth=DEPTH_PX * 2,
            hp_frac=_FULL,
            gold=int(GOLD * 3),
            kills=int(KILLS * 3),
            wand_tier=int(WANDS),
        )
        check("expected", condition=(readiness.compute(episode) == _FULL))
        check("expected", condition=(readiness.normalized_depth(episode) == _FULL))
        check("expected", condition=(readiness.normalized_power(episode) == _FULL))

    def test_shallow_room_is_limited_by_depth(self) -> None:
        """Power cannot raise BAL_min above normalized depth."""
        readiness = BalancedReadiness()
        episode = _episode(
            depth=DEPTH_PX / 2,
            hp_frac=_FULL,
            gold=int(GOLD),
            kills=int(KILLS),
            wand_tier=int(WANDS),
        )
        check(
            "expected",
            condition=(readiness.compute(episode) == readiness.normalized_depth(episode)),
        )

    def test_hp_out_of_range_is_rejected(self) -> None:
        """Hp_frac outside 0..1 is not a summary."""
        with pytest.raises(ValueError, match="hp_frac"):
            _episode(hp_frac=_FULL + 0.1)
