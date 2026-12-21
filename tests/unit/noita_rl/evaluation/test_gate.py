# Copyright 2026 the Noita RL contributors.
"""Stage graduation boundaries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from tests.unit.noita_rl.evaluation.cases import (
    aggregate,
    batch,
    check,
    desync_episode,
    lava_batch,
    reached_batch,
    scored,
    workshop_batch,
    workshop_episode,
)

from noita_rl.evaluation.gate import (
    HM1_REACH_RATE,
    MINES_HM1_REACH_RATE,
    REPLAY_RMS_PX,
    SENSE_MS_P99,
    Gate,
)

if TYPE_CHECKING:
    from noita_rl.evaluation.eval_episode import EvalEpisode

_HAZARD_CLEAR = 89
_HAZARD_MISS = 11
_LOCOMOTION = 100
_DEATHS = 1
_PERFECT = 200
_HALF = 100
_WORKSHOP = 30
_MINES = 50
_BASELINE = 0.2


def _reach(hazard_clear: int, hazard_death: int, hazard_timeout: int) -> list[EvalEpisode]:
    episodes: list[EvalEpisode] = list(batch(_LOCOMOTION, family="locomotion", outcome="clear"))
    episodes.extend(batch(hazard_clear, family="hazards", outcome="clear"))
    episodes.extend(lava_batch(hazard_death, hazard_clear))
    timeout_start = hazard_clear + hazard_death
    episodes.extend(batch(hazard_timeout, family="hazards", outcome="timeout", start=timeout_start))
    return episodes


class TestGate:
    """Canonical Stage 0-4 cutoffs on 95% bounds."""

    def test_stage_must_be_in_range(self) -> None:
        """Only stages 0 through 4 are defined."""
        stage = True
        with pytest.raises(ValueError, match="stage"):
            Gate(stage)

    def test_stage0_exact_zero_and_ceilings(self) -> None:
        """Desync must be zero and the probe must be within the ceilings."""
        episode = scored("locomotion", "clear", 0)
        result = aggregate([episode]).with_stage0(SENSE_MS_P99, REPLAY_RMS_PX)
        check("expected", condition=(Gate(0).check(result).passed))
        over = result.with_stage0(SENSE_MS_P99 + 0.1, REPLAY_RMS_PX)
        check("expected", condition=("sense_ms_p99" in Gate(0).check(over).failures))

    def test_stage0_missing_probe_fails(self) -> None:
        """Stage 0 does not pass without sense and replay evidence."""
        decision = Gate(0).check(aggregate([scored("locomotion", "clear", 0)]))
        check("expected", condition=("sense_ms_p99" in decision.failures))
        check("expected", condition=("replay_rms_px" in decision.failures))

    def test_stage0_desync_fails(self) -> None:
        """Any desync fails plumbing."""
        episode = desync_episode(1, 1)
        result = aggregate([episode]).with_stage0(SENSE_MS_P99, REPLAY_RMS_PX)
        check("expected", condition=("desync_per_1k" in Gate(0).check(result).failures))

    def test_stage1_boundaries(self) -> None:
        """Reach uses the lower bound and lava death uses the upper bound."""
        passed = Gate(1).check(aggregate(_reach(_HAZARD_CLEAR, 0, _HAZARD_MISS)))
        check("expected", condition=(passed.passed))
        short = Gate(1).check(aggregate(_reach(_HAZARD_CLEAR - 1, 0, _HAZARD_MISS + 1)))
        check("expected", condition=("reach_rate" in short.failures))
        death = Gate(1).check(aggregate(_reach(_HAZARD_CLEAR + _HAZARD_MISS - _DEATHS, _DEATHS, 0)))
        check("expected", condition=("lava_fire_death_rate" in death.failures))

    def test_stage2_clear_and_win(self) -> None:
        """Digging and combat are separate family rates."""
        good = batch(_PERFECT, family="digging", outcome="clear") + batch(
            _PERFECT,
            family="combat",
            outcome="clear",
        )
        check("expected", condition=(Gate(2).check(aggregate(good)).passed))
        bad = batch(_HALF, family="digging", outcome="clear") + batch(
            _HALF,
            family="digging",
            outcome="timeout",
            start=_HALF,
        )
        bad += batch(_PERFECT, family="combat", outcome="clear")
        decision = Gate(2).check(aggregate(bad))
        check("expected", condition=("digging_clear_rate" in decision.failures))

    def test_stage3_requires_exact_workshop(self) -> None:
        """Workshop completion is the point estimate, not an unreachable CI of 1."""
        good = workshop_batch(_WORKSHOP, "mines_chunks", "clear", reached=True)
        check("expected", condition=(Gate(3).check(aggregate(good)).passed))
        check("expected", condition=(HM1_REACH_RATE > 0))
        broken = workshop_batch(_WORKSHOP - 1, "mines_chunks", "clear", reached=True)
        missed = workshop_episode("mines_chunks", "timeout", _WORKSHOP, reached=False)
        broken.append(missed)
        check(
            "expected",
            condition=("workshop_completion" in Gate(3).check(aggregate(broken)).failures),
        )

    def test_stage4_beats_baseline(self) -> None:
        """HM1 must clear 40% and strictly beat the scripted rate."""
        result = aggregate(reached_batch(_MINES, "mines", reached=True))
        check("expected", condition=("scripted_baseline_hm1" in Gate(4).check(result).failures))
        check("expected", condition=(Gate(4).check(result.with_baseline(_BASELINE)).passed))
        lower = result.rates.mines_hm1_reach_rate
        if lower is None:
            message = "mines HM1 rate is missing"
            raise AssertionError(message)
        check("expected", condition=(lower.interval.lower >= MINES_HM1_REACH_RATE))
        tied = result.with_baseline(lower.interval.lower)
        check("expected", condition=("scripted_baseline_hm1" in Gate(4).check(tied).failures))
