"""Joint empirical activity and wait forecasts with variable-order backoff."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import cached_property
from types import MappingProxyType
from typing import Literal

import numpy as np

from .index import PrefixIndex, Selector, Snapshot
from .prefix import Anchor, Prefix
from .records import Query, Token

Estimator = Literal["neighbors", "first_order", "suffix", "suffix_replay"]


@dataclass(frozen=True, slots=True)
class Interval:
    median: float
    lower: float
    upper: float
    level: float


@dataclass(frozen=True, slots=True)
class JointSample:
    anchor: Anchor
    probability: float
    wait: float | None

    @property
    def activity(self) -> Token:
        return self.anchor.activity

    @property
    def case_key(self) -> str:
        return self.anchor.ref.case.key


def quantile(
    values: Sequence[float], weights: Sequence[float], probability: float
) -> float:
    """Inverse weighted empirical CDF."""
    order = np.argsort(values, kind="stable")
    ordered = np.asarray(values, dtype=float)[order]
    cumulative = np.cumsum(np.asarray(weights, dtype=float)[order])
    index = np.searchsorted(cumulative, cumulative[-1] * probability, side="left")
    return float(ordered[min(index, len(ordered) - 1)])


def interval(
    values: Sequence[float], weights: Sequence[float], level: float = 0.9
) -> Interval | None:
    if not 0 < level < 1:
        raise ValueError("Interval level must be between zero and one")
    if not len(values):
        return None
    order = np.argsort(values, kind="stable")
    ordered = np.asarray(values, dtype=float)[order]
    cumulative = np.cumsum(np.asarray(weights, dtype=float)[order])
    tail = (1 - level) / 2
    indexes = np.searchsorted(
        cumulative, cumulative[-1] * np.array([0.5, tail, 1 - tail])
    )
    return Interval(
        *(float(value) for value in ordered[np.minimum(indexes, len(ordered) - 1)]),
        level,
    )


def _case_weights(samples: Iterable[tuple[str, float]]) -> Mapping[str, float]:
    weights: dict[str, float] = defaultdict(float)
    for case, weight in samples:
        weights[case] += weight
    return weights


def effective_size(weights: Iterable[float]) -> float:
    weights = tuple(weights)
    squared = sum(weight * weight for weight in weights)
    return sum(weights) ** 2 / squared if squared else 0.0


@dataclass(frozen=True)
class Forecast:
    samples: tuple[JointSample, ...]
    status: str
    context_cases: int
    context_scale: float
    context_version: str
    context_labels: frozenset[Token]
    distinct_cases: int
    effective_cases: float
    timing_coverage: float
    survival_probability: float | None
    survival_timing_coverage: float
    timing_reference: str
    absolute_origin: datetime | None
    level: float
    unresolved_tail: float = 0.0
    tail_through: float | None = None
    censoring_cases: int = 0
    survival_cases: int = 0
    idle_seconds: float | None = None

    @cached_property
    def probabilities(self) -> Mapping[Token, float]:
        probabilities: dict[Token, float] = defaultdict(float)
        for sample in self.samples:
            probabilities[sample.activity] += sample.probability
        return MappingProxyType(dict(probabilities))

    @cached_property
    def _intervals(self) -> dict[tuple[Token | None, float], Interval | None]:
        return {}

    def wait_interval(
        self, activity: Token | None = None, *, level: float | None = None
    ) -> Interval | None:
        level = self.level if level is None else level
        key = activity, level
        if key not in self._intervals:
            timed = [
                (sample.wait, sample.probability)
                for sample in self.samples
                if sample.wait is not None
                and (activity is None or sample.activity == activity)
            ]
            self._intervals[key] = interval(
                [wait for wait, _ in timed], [weight for _, weight in timed], level
            )
        return self._intervals[key]

    def absolute_interval(
        self,
        activity: Token | None = None,
        *,
        level: float | None = None,
    ) -> tuple[datetime, datetime, datetime] | None:
        waits = self.wait_interval(activity, level=level)
        if self.absolute_origin is None or waits is None:
            return None
        return tuple(
            self.absolute_origin + timedelta(seconds=wait)
            for wait in (waits.median, waits.lower, waits.upper)
        )

    def draw(self, rng: np.random.Generator) -> JointSample | None:
        if not self.samples or (
            self.unresolved_tail and rng.random() < self.unresolved_tail
        ):
            return None
        weights = np.array([sample.probability for sample in self.samples])
        return self.samples[rng.choice(len(weights), p=weights / weights.sum())]


def _pool(
    indexes: Iterable[int],
    snapshot: Snapshot,
    weights: Mapping[int, float] | None = None,
) -> tuple[dict[int, float], float]:
    candidates = {
        index: 1.0 if weights is None else weights[index] for index in indexes
    }
    if weights is not None:
        candidates = {
            index: weight for index, weight in candidates.items() if weight > 0
        }
    groups: dict[str, list[int]] = defaultdict(list)
    for index in candidates:
        groups[snapshot.rows[index].ref.case.key].append(index)
    group_weights = []
    for group in groups.values():
        best = max(candidates[index] for index in group)
        group_weights.append(best)
        ratio = best / sum(candidates[index] for index in group)
        for index in group:
            candidates[index] *= ratio
    total = sum(group_weights)
    return (
        {index: weight / total for index, weight in candidates.items()}
        if total
        else {},
        effective_size(group_weights),
    )


def _mix(
    base: dict[int, float], other: Mapping[int, float], weight: float
) -> dict[int, float]:
    if not base:
        return dict(other)
    if not other or weight <= 0:
        return base
    combined = {index: value * (1 - weight) for index, value in base.items()}
    for index, value in other.items():
        combined[index] = combined.get(index, 0.0) + value * weight
    return combined


class Forecaster:
    def __init__(
        self,
        index: PrefixIndex,
        *,
        estimator: Estimator = "neighbors",
        timing: bool = True,
        business: bool = False,
        tau: float = 0.25,
        smoothing: float = 8.0,
        level: float = 0.9,
    ):
        if estimator not in {"neighbors", "first_order", "suffix", "suffix_replay"}:
            raise ValueError(f"Unknown estimator {estimator!r}")
        if (
            not math.isfinite(tau)
            or tau <= 0
            or not math.isfinite(smoothing)
            or smoothing <= 0
        ):
            raise ValueError("tau and smoothing must be finite and positive")
        if not 0 < level < 1:
            raise ValueError("Interval level must be between zero and one")
        self.index = index
        self.estimator = estimator
        self.timing = timing
        self.business = business
        self.tau = tau
        self.smoothing = smoothing
        self.level = level

    def _weights(
        self, prefix: Prefix, snapshot: Snapshot, query: Query
    ) -> dict[int, float]:
        base, _ = _pool(
            snapshot.observed if prefix.count else snapshot.starts, snapshot
        )
        suffixes = (
            prefix.suffixes[:1] if self.estimator == "first_order" else prefix.suffixes
        )
        for suffix in suffixes:
            bucket, size = _pool(snapshot.suffix.get(suffix, ()), snapshot)
            base = _mix(base, bucket, size / (size + self.smoothing))
        if self.estimator in {"first_order", "suffix"}:
            return base
        matches = snapshot.nearest(prefix, timing=self.timing, business=self.business)
        weights = {
            match.index: math.exp(-match.distance.value / self.tau) for match in matches
        }
        neighbors, size = _pool(weights, snapshot, weights)
        if self.estimator == "suffix_replay":
            return neighbors
        strength = (
            weights[matches[0].index] * matches[0].distance.coverage if matches else 0.0
        )
        return _mix(base, neighbors, strength * size / (size + self.smoothing))

    def _distribution(
        self,
        prefix: Prefix,
        snapshot: Snapshot,
        query: Query,
        history_cutoff: datetime,
    ) -> tuple[dict[int, float], float, float | None, int]:
        return self._weights(prefix, snapshot, query), 0.0, None, 0

    def forecast(
        self,
        query: Query,
        *,
        condition: Selector | None = None,
        level: float | None = None,
    ) -> Forecast:
        if query.case.process_key != self.index.log.process_key:
            raise ValueError("Query and history must belong to the same process")
        prefix = self.index.encoder.encode(query)
        snapshot = self.index.snapshot(
            query.cutoff, exclude=query.case.key, condition=condition
        )
        return self.predict_prefix(query, prefix, snapshot, level=level)

    def predict_prefix(
        self,
        query: Query,
        prefix: Prefix,
        snapshot: Snapshot,
        *,
        level: float | None = None,
        history_cutoff: datetime | None = None,
    ) -> Forecast:
        level = self.level if level is None else level
        if not 0 < level < 1:
            raise ValueError("Interval level must be between zero and one")
        if not query.event_anchored and query.complete_cutoff and prefix.count:
            snapshot = snapshot.clock_only
        weights, tail, tail_through, censoring_cases = self._distribution(
            prefix,
            snapshot,
            query,
            history_cutoff or query.cutoff,
        )
        idle = prefix.idle
        wait_unknown = prefix.anchor is None or bool(
            query.events and not query.events[-1].time_valid
        )
        condition_wait = idle is not None and not query.event_anchored
        status = "empty_context" if not weights else "ok"
        known_mass = tail + sum(
            weight
            for index, weight in weights.items()
            if snapshot.rows[index].delay is not None
        )
        survival_cases = len(
            {
                snapshot.rows[index].ref.case.key
                for index in weights
                if snapshot.rows[index].delay is not None
            }
        )
        surviving = None
        if condition_wait and (weights or tail):
            filtered = {
                index: weight
                for index, weight in weights.items()
                if (delay := snapshot.rows[index].delay) is not None and delay > idle
            }
            mass = sum(filtered.values())
            observed_tail = (
                tail if tail_through is not None and idle <= tail_through else 0.0
            )
            surviving = (mass + observed_tail) / known_mass if known_mass else None
            if mass:
                weights = filtered
                tail = observed_tail
            else:
                status = "unconditioned_activity_fallback"
                wait_unknown = True
                if tail_through is not None and idle > tail_through:
                    surviving = None
            if tail_through is not None:
                tail_through = max(0.0, tail_through - idle)
        event_mass = sum(weights.values())
        if condition_wait and status == "unconditioned_activity_fallback" and tail:
            tail = 1.0
        elif event_mass + tail:
            tail /= event_mass + tail
        wait_origin = query.cutoff if condition_wait else prefix.anchor
        absolute_origin = (
            wait_origin
            if (
                self.index.log.absolute_time
                and not wait_unknown
                and query.complete_cutoff
            )
            else None
        )
        samples = []
        for index, weight in weights.items():
            anchor = snapshot.rows[index]
            wait = anchor.delay
            if wait_unknown:
                wait = None
            elif condition_wait and wait is not None:
                wait -= idle
            samples.append(JointSample(anchor, weight / event_mass, wait))
        support = _case_weights(
            (sample.case_key, sample.probability) for sample in samples
        )
        labels = frozenset(
            snapshot.rows[index].activity
            for index in (snapshot.observed if prefix.count else snapshot.starts)
        )
        return Forecast(
            tuple(samples),
            status,
            snapshot.case_count,
            snapshot.scale,
            snapshot.version,
            labels,
            len(support),
            effective_size(support.values()),
            sum(sample.probability for sample in samples if sample.wait is not None),
            surviving,
            known_mass,
            "cutoff" if condition_wait else "anchor",
            absolute_origin,
            level,
            tail,
            tail_through,
            censoring_cases,
            survival_cases,
            idle,
        )
