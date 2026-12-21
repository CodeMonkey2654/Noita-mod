# Copyright 2026 the Noita RL contributors.
"""Deterministic means and 95% confidence intervals."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from noita_rl.evaluation.confidence_interval import ConfidenceInterval

if TYPE_CHECKING:
    from collections.abc import Sequence

_LEVEL = 0.975
_Z = 1.959963984540054
_BETA_ITERS = 200
_BETA_EPS = 3e-14
_BETA_TINY = 1e-30
_ONE = 1.0
_ZERO = 0.0
_SNAP = 1e-12

SummaryKind = Literal["continuous", "proportion"]


def _log_beta(alpha: float, beta: float) -> float:
    return math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)


def _betacf(alpha: float, beta: float, value: float) -> float:
    """Lentz continued fraction for the incomplete beta."""
    qab = alpha + beta
    qap = alpha + _ONE
    qam = alpha - _ONE
    c_term = _ONE
    d_term = _ONE - qab * value / qap
    if abs(d_term) < _BETA_TINY:
        d_term = _BETA_TINY
    d_term = _ONE / d_term
    height = d_term
    for index in range(1, _BETA_ITERS + 1):
        twice = 2 * index
        numerator = index * (beta - index) * value / ((qam + twice) * (alpha + twice))
        d_term = _ONE + numerator * d_term
        if abs(d_term) < _BETA_TINY:
            d_term = _BETA_TINY
        c_term = _ONE + numerator / c_term
        if abs(c_term) < _BETA_TINY:
            c_term = _BETA_TINY
        d_term = _ONE / d_term
        height *= d_term * c_term
        numerator = -(alpha + index) * (qab + index) * value / ((alpha + twice) * (qap + twice))
        d_term = _ONE + numerator * d_term
        if abs(d_term) < _BETA_TINY:
            d_term = _BETA_TINY
        c_term = _ONE + numerator / c_term
        if abs(c_term) < _BETA_TINY:
            c_term = _BETA_TINY
        d_term = _ONE / d_term
        delta = d_term * c_term
        height *= delta
        if abs(delta - _ONE) < _BETA_EPS:
            return height
    message = "incomplete beta did not converge"
    raise RuntimeError(message)


def _regularized_beta(alpha: float, beta: float, value: float) -> float:
    if value <= _ZERO:
        return _ZERO
    if value >= _ONE:
        return _ONE
    front = math.exp(
        alpha * math.log(value) + beta * math.log(_ONE - value) - _log_beta(alpha, beta),
    )
    split = (alpha + _ONE) / (alpha + beta + 2 * _ONE)
    if value < split:
        return front * _betacf(alpha, beta, value) / alpha
    return _ONE - front * _betacf(beta, alpha, _ONE - value) / beta


def _student_t(df: int) -> float:
    """Two-sided 95% Student-t critical value for ``df`` degrees of freedom."""
    low = _ZERO
    high = _ONE

    def cdf(point: float) -> float:
        fraction = df / (df + point * point)
        tail = 0.5 * _regularized_beta(df / 2, 0.5, fraction)
        return _ONE - tail

    while cdf(high) < _LEVEL:
        high *= 2
    for _ in range(80):
        mid = 0.5 * (low + high)
        if cdf(mid) < _LEVEL:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _wilson(successes: int, trials: int) -> tuple[float, float]:
    proportion = successes / trials
    z2 = _Z * _Z
    denom = _ONE + z2 / trials
    center = (proportion + z2 / (2 * trials)) / denom
    margin = _Z * math.sqrt(proportion * (_ONE - proportion) / trials + z2 / (4 * trials * trials))
    margin /= denom
    return _snap(center - margin), _snap(center + margin)


def _snap(value: float) -> float:
    clipped = min(_ONE, max(_ZERO, value))
    if clipped < _SNAP:
        return _ZERO
    if _ONE - clipped < _SNAP:
        return _ONE
    return clipped


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        message = "sample values must be real numbers"
        raise TypeError(message)
    number = float(value)
    if not math.isfinite(number):
        message = "sample values must be finite"
        raise ValueError(message)
    return number


@dataclass(frozen=True, slots=True)
class Statistics:
    """Mean, sample standard deviation, and the canonical 95% interval."""

    n: int
    mean: float
    std: float
    interval: ConfidenceInterval
    kind: SummaryKind

    def __init__(self, values: Sequence[float]) -> None:
        """Summarize a continuous sample."""
        _fill(self, tuple(_number(value) for value in values))

    @classmethod
    def proportion(cls, successes: int, trials: int) -> Statistics:
        """Wilson interval for ``successes`` successes in ``trials`` trials."""
        _counts(successes, trials)
        instance = cls.__new__(cls)
        mean = successes / trials
        if trials == 1 or successes in {0, trials}:
            deviation = _ZERO
        else:
            spread = successes * (_ONE - mean) ** 2 + (trials - successes) * mean**2
            deviation = math.sqrt(spread / (trials - 1))
        lower, upper = _wilson(successes, trials)
        object.__setattr__(instance, "n", trials)
        object.__setattr__(instance, "mean", mean)
        object.__setattr__(instance, "std", deviation)
        object.__setattr__(instance, "interval", ConfidenceInterval(lower=lower, upper=upper))
        object.__setattr__(instance, "kind", "proportion")
        return instance


def _counts(successes: int, trials: int) -> None:
    if isinstance(successes, bool) or isinstance(trials, bool):
        message = "successes and trials must be ints"
        raise TypeError(message)
    if not isinstance(successes, int) or not isinstance(trials, int):
        message = "successes and trials must be ints"
        raise TypeError(message)
    if trials < 1 or successes < 0 or successes > trials:
        message = "successes must be between 0 and trials"
        raise ValueError(message)


def _fill(target: Statistics, sample: tuple[float, ...]) -> None:
    if not sample:
        message = "statistics require at least one value"
        raise ValueError(message)
    count = len(sample)
    mean = statistics.fmean(sample)
    deviation = statistics.stdev(sample) if count > 1 else _ZERO
    if deviation == _ZERO or count == 1:
        lower, upper = mean, mean
    else:
        margin = _student_t(count - 1) * deviation / math.sqrt(count)
        lower, upper = mean - margin, mean + margin
    object.__setattr__(target, "n", count)
    object.__setattr__(target, "mean", mean)
    object.__setattr__(target, "std", deviation)
    object.__setattr__(target, "interval", ConfidenceInterval(lower=lower, upper=upper))
    object.__setattr__(target, "kind", "continuous")
