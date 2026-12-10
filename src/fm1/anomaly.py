"""Empirical anomaly scores and per-case calibration."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from .forecast import Forecast, quantile
from .records import Token


@dataclass(frozen=True, slots=True)
class Anomaly:
    activity: Token | None
    wait: float | None
    activity_score: float | None
    timing_score: float | None
    ongoing_score: float | None
    activity_probability: float | None
    timing_tail: float | None
    survival_probability: float | None
    distinct_cases: int
    timing_cases: int
    status: str


def _score(probability: float | None) -> float | None:
    if probability is None:
        return None
    return -math.log(min(1.0, probability)) if probability > 0 else math.inf


def event_score(forecast: Forecast, activity: Token, wait: float | None) -> Anomaly:
    if wait is not None and (not math.isfinite(wait) or wait < 0):
        raise ValueError("Observed wait must be finite and nonnegative")
    probability = forecast.probabilities.get(activity)
    samples = [
        sample
        for sample in forecast.samples
        if sample.activity == activity and sample.wait is not None
    ]
    tail = None
    if samples and wait is not None:
        mass = sum(sample.probability for sample in samples)
        lower = sum(sample.probability for sample in samples if sample.wait <= wait)
        upper = sum(sample.probability for sample in samples if sample.wait >= wait)
        tail = min(1.0, 2 * min(lower, upper) / mass)
    status = (
        "ok"
        if probability is not None
        else (
            "empty_context"
            if not forecast.samples
            else "unseen_activity"
            if activity not in forecast.context_labels
            else "unsupported_activity"
        )
    )
    return Anomaly(
        activity,
        wait,
        _score(probability),
        _score(tail),
        None,
        probability,
        tail,
        None,
        forecast.distinct_cases,
        len({sample.case_key for sample in samples}),
        status,
    )


def delay_score(forecast: Forecast) -> Anomaly:
    survival = forecast.survival_probability
    return Anomaly(
        None,
        forecast.idle_seconds,
        None,
        None,
        _score(survival),
        None,
        None,
        survival,
        forecast.distinct_cases,
        forecast.survival_cases + forecast.censoring_cases,
        "ok" if survival is not None else "unsupported_survival",
    )


@dataclass(frozen=True, slots=True)
class AlertThresholds:
    activity: float | None
    timing: float | None
    ongoing: float | None

    def flags(self, score: Anomaly) -> tuple[str, ...]:
        return tuple(
            source
            for source, value, threshold in (
                ("activity", score.activity_score, self.activity),
                ("timing", score.timing_score, self.timing),
                ("ongoing", score.ongoing_score, self.ongoing),
            )
            if value is not None and threshold is not None and value > threshold
        )


def calibrate(
    cases: Iterable[Iterable[Anomaly]], *, alert_rate: float = 0.05
) -> AlertThresholds:
    """Calibrate each source against earlier case-level score maxima."""
    if not 0 < alert_rate < 1:
        raise ValueError("Alert rate must be between zero and one")
    sources = "activity_score", "timing_score", "ongoing_score"
    maxima = {source: [] for source in sources}
    for scores in cases:
        scores = tuple(scores)
        for source in sources:
            values = [
                value
                for score in scores
                if (value := getattr(score, source)) is not None
            ]
            if values:
                maxima[source].append(max(values))
    return AlertThresholds(
        *(
            quantile(values, [1.0] * len(values), 1 - alert_rate) if values else None
            for values in maxima.values()
        )
    )
