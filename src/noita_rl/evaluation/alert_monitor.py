# Copyright 2026 the Noita RL contributors.
"""Record a fatal desync alert and flag the other spec alerts."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from noita_rl.evaluation.alert import Alert

if TYPE_CHECKING:
    from noita_rl.tracker import Tracker

DESYNC_PER_1K = "env/desync_per_1k"
SENSE_MS_P99 = "mod/sense_ms_p99"
ECHO_MISMATCH_RATE = "act/echo_mismatch_rate"
POLICY_ENTROPY = "policy/entropy"
TRAIN_STEP = "train/step"
BAL_MIN = "eval/bal_min"
NORMALIZED_DEPTH = "eval/normalized_depth"

SENSE_LIMIT = 3.0
ECHO_LIMIT = 0.01
ENTROPY_LIMIT = 0.05
ENTROPY_STEPS = 500_000
DEPTH_HIGH = 0.75
BAL_LOW = 0.5
_ZERO = 0.0
_ONE = 1.0


def _finite(metrics: dict[str, float], key: str) -> float | None:
    if key not in metrics:
        return None
    value = metrics[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        message = f"{key} must be a real number"
        raise TypeError(message)
    number = float(value)
    if not math.isfinite(number):
        message = f"{key} must be finite"
        raise ValueError(message)
    return number


class AlertMonitor:
    """Check the published metric names and record any crossings."""

    def __init__(self, tracker: Tracker) -> None:
        """Remember where alerts are recorded."""
        self.tracker = tracker

    def check(self, metrics: dict[str, float]) -> list[Alert]:
        """Return this dict's alerts. Nothing is stored, and the run stays open."""
        alerts: list[Alert] = []
        self._desync(metrics, alerts)
        self._above(metrics, SENSE_MS_P99, SENSE_LIMIT, alerts, "sense p99 is above 3 ms")
        self._echo(metrics, alerts)
        self._entropy(metrics, alerts)
        self._speed_dive(metrics, alerts)
        if alerts:
            step_value = _finite(metrics, TRAIN_STEP)
            step = 0 if step_value is None else int(step_value)
            self.tracker.on_metrics({f"alert/{alert.metric}": 1.0 for alert in alerts}, step)
        return alerts

    def _desync(self, metrics: dict[str, float], alerts: list[Alert]) -> None:
        value = _finite(metrics, DESYNC_PER_1K)
        if value is None:
            return
        if value < _ZERO:
            message = "env/desync_per_1k must be non-negative"
            raise ValueError(message)
        if value > _ZERO:
            alerts.append(
                Alert(
                    metric=DESYNC_PER_1K,
                    value=value,
                    threshold=_ZERO,
                    fatal=True,
                    message="desync rate is above zero",
                ),
            )

    def _above(
        self,
        metrics: dict[str, float],
        key: str,
        limit: float,
        alerts: list[Alert],
        text: str,
    ) -> None:
        value = _finite(metrics, key)
        if value is None:
            return
        if value < _ZERO:
            message = f"{key} must be non-negative"
            raise ValueError(message)
        if value > limit:
            alerts.append(
                Alert(metric=key, value=value, threshold=limit, fatal=False, message=text),
            )

    def _echo(self, metrics: dict[str, float], alerts: list[Alert]) -> None:
        value = _finite(metrics, ECHO_MISMATCH_RATE)
        if value is None:
            return
        if value < _ZERO or value > _ONE:
            message = "act/echo_mismatch_rate must be between 0 and 1"
            raise ValueError(message)
        if value > ECHO_LIMIT:
            alerts.append(
                Alert(
                    metric=ECHO_MISMATCH_RATE,
                    value=value,
                    threshold=ECHO_LIMIT,
                    fatal=False,
                    message="echo mismatch rate is above 0.01",
                ),
            )

    def _entropy(self, metrics: dict[str, float], alerts: list[Alert]) -> None:
        entropy = _finite(metrics, POLICY_ENTROPY)
        if entropy is None:
            return
        if entropy < _ZERO:
            message = "policy/entropy must be non-negative"
            raise ValueError(message)
        step = _finite(metrics, TRAIN_STEP)
        if step is None:
            return
        if step < _ZERO:
            message = "train/step must be non-negative"
            raise ValueError(message)
        if step >= ENTROPY_STEPS or entropy >= ENTROPY_LIMIT:
            return
        alerts.append(
            Alert(
                metric=POLICY_ENTROPY,
                value=entropy,
                threshold=ENTROPY_LIMIT,
                fatal=False,
                message="policy entropy collapsed in the first 500k steps",
            ),
        )

    def _speed_dive(self, metrics: dict[str, float], alerts: list[Alert]) -> None:
        bal = _finite(metrics, BAL_MIN)
        depth = _finite(metrics, NORMALIZED_DEPTH)
        if bal is None or depth is None:
            return
        if bal < _ZERO or bal > _ONE or depth < _ZERO or depth > _ONE:
            message = "eval/bal_min and eval/normalized_depth must be between 0 and 1"
            raise ValueError(message)
        if depth >= DEPTH_HIGH and bal < BAL_LOW:
            alerts.append(
                Alert(
                    metric=BAL_MIN,
                    value=bal,
                    threshold=BAL_LOW,
                    fatal=False,
                    message="high depth with low BAL_min indicates speed-diving",
                ),
            )
