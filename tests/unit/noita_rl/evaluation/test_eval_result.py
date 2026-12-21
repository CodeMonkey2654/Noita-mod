# Copyright 2026 the Noita RL contributors.
"""Eval results."""

from __future__ import annotations

import pytest
from tests.unit.noita_rl.evaluation.cases import aggregate, check, scored

from noita_rl.evaluation.gate import REPLAY_RMS_PX, SENSE_MS_P99

_BASELINE = 0.4


class TestEvalResult:
    """Probe and baseline attachments."""

    def test_stage0_and_baseline_round_trip(self) -> None:
        """Measurements replace onto a frozen result."""
        base = aggregate([scored("locomotion", "clear", 0)])
        result = base.with_stage0(SENSE_MS_P99, REPLAY_RMS_PX).with_baseline(_BASELINE)
        check("expected", condition=(result.sense_ms_p99 == SENSE_MS_P99))
        check("expected", condition=(result.replay_rms_px == REPLAY_RMS_PX))
        check("expected", condition=(result.scripted_hm1_rate == _BASELINE))

    def test_corrupt_sense_probe_is_rejected(self) -> None:
        """Stage 0 never sees a negative or non-finite sense time."""
        result = aggregate([scored("locomotion", "clear", 0)])
        with pytest.raises(ValueError, match="sense_ms_p99"):
            result.with_stage0(-1.0, REPLAY_RMS_PX)
        with pytest.raises(ValueError, match="sense_ms_p99"):
            result.with_stage0(float("nan"), REPLAY_RMS_PX)

    def test_baseline_above_one_is_rejected(self) -> None:
        """A scripted rate has to be a proportion."""
        with pytest.raises(ValueError, match="scripted_hm1_rate"):
            aggregate([scored("locomotion", "clear", 0)]).with_baseline(1.5)
