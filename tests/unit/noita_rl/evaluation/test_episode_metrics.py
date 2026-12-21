# Copyright 2026 the Noita RL contributors.
"""Episode aggregation."""

from __future__ import annotations

import pytest
from tests.unit.noita_rl.evaluation.cases import aggregate, check, desync_episode, scored

from noita_rl.evaluation.episode_metrics import EpisodeMetrics
from noita_rl.evaluation.eval_suite import EvalSuite
from noita_rl.evaluation.held_scenario import HeldScenario

_STEPS = 2
_PER_1K = 1000.0


class TestEpisodeMetrics:
    """Sealing and family breakdowns."""

    def test_groups_by_scenario_and_stage(self) -> None:
        """Locomotion lands in stage 1 and keeps its scenario key."""
        result = aggregate([scored("locomotion", "clear", 0), scored("combat", "clear", 1)])
        check("expected", condition=(result.by_scenario[0].key == "combat"))
        check("expected", condition=({row.key for row in result.by_stage} == {"1", "2"}))
        check("expected", condition=(result.desync_per_1k == 0.0))

    def test_desync_rate_uses_steps(self) -> None:
        """One desync in two steps is 500 per thousand."""
        episode = desync_episode(_STEPS, 1)
        check("expected", condition=(aggregate([episode]).desync_per_1k == _PER_1K / _STEPS))

    def test_sealed_metrics_reject_more_episodes(self) -> None:
        """A result cannot be changed by a later add."""
        metrics = EpisodeMetrics()
        metrics.add(scored("locomotion", "clear", 0))
        suite = EvalSuite("held_out", [(HeldScenario(name="locomotion", family="locomotion"), 0)])
        metrics.result(suite)
        with pytest.raises(RuntimeError, match="sealed"):
            metrics.add(scored("locomotion", "clear", 1))
