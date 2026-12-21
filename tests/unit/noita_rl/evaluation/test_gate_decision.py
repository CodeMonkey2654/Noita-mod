# Copyright 2026 the Noita RL contributors.
"""Gate decisions."""

from __future__ import annotations

import pytest

from noita_rl.evaluation.gate_decision import GateDecision


class TestGateDecision:
    """Pass and failure list stay consistent."""

    def test_pass_cannot_list_failures(self) -> None:
        """A pass with failures is not a decision."""
        with pytest.raises(ValueError, match="passed"):
            GateDecision(stage=1, passed=True, failures=("reach_rate",))
