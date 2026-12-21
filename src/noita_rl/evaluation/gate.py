# Copyright 2026 the Noita RL contributors.
"""Stage 0-4 graduation checks against the canonical cutoffs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from noita_rl.evaluation.gate_decision import GateDecision

if TYPE_CHECKING:
    from noita_rl.evaluation.eval_result import EvalResult
    from noita_rl.evaluation.statistics import Statistics

# High-is-good rates use the 95% CI lower bound.
# Low-is-good rates use the upper bound, which is what can show the rate is
# below the cutoff. Exact 0 and exact 1 use the point estimate: a Wilson
# interval on a finite perfect sample never collapses to 0 or 1.
DESYNC_PER_1K = 0.0
REPLAY_RMS_PX = 8.0
SENSE_MS_P99 = 2.5
REACH_RATE = 0.90
LAVA_FIRE_DEATH_RATE = 0.05
DIGGING_CLEAR_RATE = 0.80
COMBAT_WIN_RATE = 0.75
HM1_REACH_RATE = 0.70
WORKSHOP_COMPLETION = 1.0
MINES_HM1_REACH_RATE = 0.40
_STAGES = frozenset({0, 1, 2, 3, 4})
_MINES_STAGE = 4


class Gate:
    """Apply one curriculum stage's baked thresholds to an ``EvalResult``."""

    def __init__(self, stage: int) -> None:
        """Select stage 0, 1, 2, 3, or 4."""
        if isinstance(stage, bool) or not isinstance(stage, int) or stage not in _STAGES:
            message = "stage must be an int in 0..4"
            raise ValueError(message)
        self.stage = stage

    def check(self, result: EvalResult) -> GateDecision:
        """Return the graduation decision for this stage."""
        checks = {
            0: _stage0,
            1: _stage1,
            2: _stage2,
            3: _stage3,
            _MINES_STAGE: _stage4,
        }
        failures = checks[self.stage](result)
        return GateDecision(stage=self.stage, passed=not failures, failures=failures)


def _stage0(result: EvalResult) -> tuple[str, ...]:
    failures: list[str] = []
    if result.desync_per_1k > DESYNC_PER_1K:
        failures.append("desync_per_1k")
    _ceiling(result.replay_rms_px, REPLAY_RMS_PX, "replay_rms_px", failures)
    _ceiling(result.sense_ms_p99, SENSE_MS_P99, "sense_ms_p99", failures)
    return tuple(failures)


def _stage1(result: EvalResult) -> tuple[str, ...]:
    return (
        *_at_least(result.rates.reach_rate, REACH_RATE, "reach_rate"),
        *_below(result.rates.lava_fire_death_rate, LAVA_FIRE_DEATH_RATE, "lava_fire_death_rate"),
    )


def _stage2(result: EvalResult) -> tuple[str, ...]:
    return (
        *_at_least(result.rates.digging_clear_rate, DIGGING_CLEAR_RATE, "digging_clear_rate"),
        *_at_least(result.rates.combat_win_rate, COMBAT_WIN_RATE, "combat_win_rate"),
    )


def _stage3(result: EvalResult) -> tuple[str, ...]:
    return (
        *_at_least(result.rates.hm1_reach_rate, HM1_REACH_RATE, "hm1_reach_rate"),
        *_exact(result.rates.workshop_completion_rate, WORKSHOP_COMPLETION, "workshop_completion"),
    )


def _stage4(result: EvalResult) -> tuple[str, ...]:
    rate = result.rates.mines_hm1_reach_rate
    failures = list(_at_least(rate, MINES_HM1_REACH_RATE, "mines_hm1_reach_rate"))
    baseline = result.scripted_hm1_rate
    if baseline is None or rate is None or rate.interval.lower <= baseline:
        failures.append("scripted_baseline_hm1")
    return tuple(failures)


def _at_least(stat: Statistics | None, threshold: float, code: str) -> tuple[str, ...]:
    if stat is None or stat.interval.lower < threshold:
        return (code,)
    return ()


def _below(stat: Statistics | None, threshold: float, code: str) -> tuple[str, ...]:
    if stat is None or stat.interval.upper >= threshold:
        return (code,)
    return ()


def _exact(stat: Statistics | None, threshold: float, code: str) -> tuple[str, ...]:
    if stat is None or stat.mean != threshold:
        return (code,)
    return ()


def _ceiling(value: float | None, threshold: float, code: str, failures: list[str]) -> None:
    if value is None or value > threshold:
        failures.append(code)
