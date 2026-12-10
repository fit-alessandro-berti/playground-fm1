"""Supported process KPIs and scenario comparison with censoring bounds."""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from .forecast import Interval, interval
from .prefix import seconds
from .records import Case, Marker, Query, Token
from .rollout import Rollout, RolloutConfig, Scenario, Simulator


@dataclass(frozen=True, slots=True)
class DeadlineRule:
    key: str
    anchor: Literal["absolute", "verified_start", "first_observed_event"] = "absolute"
    seconds_per_unit: float = 3600.0
    known_from: Literal["mapped", "start", "first_event"] = "mapped"

    def __post_init__(self):
        if self.anchor not in {"absolute", "verified_start", "first_observed_event"}:
            raise ValueError("Unknown deadline anchor")
        if self.known_from not in {"mapped", "start", "first_event"}:
            raise ValueError("Unknown deadline provenance")
        if not math.isfinite(self.seconds_per_unit) or self.seconds_per_unit <= 0:
            raise ValueError("Deadline units must convert to positive seconds")

    def resolve(self, query: Query) -> datetime | None:
        case = query.case
        visible_at = case.known_from.get(self.key)
        if visible_at is None and self.known_from == "start":
            visible_at = case.start_known_at
        if visible_at is None and self.known_from == "first_event" and query.events:
            first = query.events[0]
            visible_at = max(first.time, first.available_at)
        value = case.attributes.get(self.key)
        if (
            visible_at is None
            or visible_at > query.cutoff
            or value is None
            or not value.present
        ):
            return None
        if self.anchor == "absolute":
            raw = value.value
            if isinstance(raw, datetime) and (raw.tzinfo is None) == (
                query.cutoff.tzinfo is None
            ):
                return raw
            return None
        if self.anchor == "verified_start":
            start = (
                case.start
                if case.start_known_at and case.start_known_at <= query.cutoff
                else None
            )
        else:
            start = (
                query.events[0].time
                if query.events and query.events[0].time_valid
                else None
            )
        duration = value.value
        if (
            start is not None
            and isinstance(duration, (int, float))
            and not isinstance(duration, bool)
        ):
            duration *= self.seconds_per_unit
            if math.isfinite(duration) and duration >= 0:
                return start + timedelta(seconds=duration)
        return None


@dataclass(frozen=True, slots=True)
class CostRule:
    key: str
    unit: str
    aggregation: Literal["sum", "latest"]
    activities: Collection[Token] | None = None
    multiplier: float = 1.0

    def __post_init__(self):
        if self.aggregation not in {"sum", "latest"}:
            raise ValueError("Cost aggregation must be sum or latest")
        if not self.unit or not math.isfinite(self.multiplier) or self.multiplier <= 0:
            raise ValueError("Cost needs a unit and a positive conversion factor")

    def aggregate(self, events) -> float | None:
        values = []
        for event in events:
            if event.activity == Marker.END or (
                self.activities is not None and event.activity not in self.activities
            ):
                continue
            field = event.attributes.get(self.key)
            value = field.value if field and field.present else None
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                values.append(None)
            else:
                values.append(value * self.multiplier)
        if self.aggregation == "latest":
            return next(
                (value for value in reversed(values) if value is not None), None
            )
        return sum(values) if all(value is not None for value in values) else None


def rework(activities, selected: Collection[Token] | None = None) -> int:
    seen = set()
    count = 0
    for activity in activities:
        if activity == Marker.END or (
            selected is not None and activity not in selected
        ):
            continue
        count += activity in seen
        seen.add(activity)
    return count


@dataclass(frozen=True, slots=True)
class ActualKPIs:
    trace_duration: float | None
    verified_lead_time: float | None
    rework_count: int
    on_time: bool | None
    cost: float | None


def actual_kpis(
    case: Case,
    *,
    deadline: datetime | None = None,
    cost: CostRule | None = None,
) -> ActualKPIs:
    closure = case.closure
    if closure is None:
        raise ValueError("Actual case KPIs require a completed trace")
    events = case.events
    duration = (
        seconds(
            events[0].time,
            events[-1].time,
            events[0].time_valid and events[-1].time_valid,
        )
        if events
        else None
    )
    lead = (
        seconds(case.start, closure.time, closure.time_valid)
        if case.start and not closure.assumed
        else None
    )
    return ActualKPIs(
        duration,
        lead,
        rework(event.activity for event in events),
        closure.time <= deadline
        if deadline is not None and closure.time_valid
        else None,
        cost.aggregate(events) if cost else None,
    )


@dataclass(frozen=True, slots=True)
class KPIDistribution:
    remaining_time: Interval | None
    trace_duration: Interval | None
    verified_lead_time: Interval | None
    rework_count: Interval | None
    on_time_bounds: tuple[float, float] | None
    cost: Interval | None
    cost_coverage: float | None
    cost_unit: str | None


def predicted_kpis(
    query: Query,
    rollout: Rollout,
    *,
    deadline: DeadlineRule | None = None,
    cost: CostRule | None = None,
    level: float = 0.9,
) -> KPIDistribution:
    reworks = []
    durations = []
    lead_times = []
    costs = []
    case = query.case
    start = (
        case.start
        if (
            case.start_known_at is not None
            and case.start_known_at <= query.cutoff
            and rollout.duration_kpi == "time to verified case closure"
        )
        else None
    )
    for path in rollout.paths:
        if not path.completed:
            continue
        events = (*query.events, *path.suffix)
        reworks.append(rework(event.activity for event in events))
        recorded = [event for event in events if event.activity != Marker.END]
        if recorded:
            first, last = recorded[0], recorded[-1]
            duration = seconds(
                first.time,
                last.time,
                (
                    getattr(first, "time_valid", True)
                    and getattr(last, "time_valid", True)
                ),
            )
            if duration is not None:
                durations.append(duration)
        if start is not None:
            lead = seconds(start, path.completion)
            if lead is not None:
                lead_times.append(lead)
        if cost and (amount := cost.aggregate(events)) is not None:
            costs.append(amount)

    def distribution(points):
        return interval(points, [1.0] * len(points), level)

    due = deadline.resolve(query) if deadline else None
    return KPIDistribution(
        rollout.remaining_time(level=level),
        distribution(durations),
        distribution(lead_times),
        distribution(reworks),
        rollout.deadline_bounds(due) if due is not None else None,
        distribution(costs),
        len(costs) / len(rollout.paths) if cost else None,
        cost.unit if cost else None,
    )


@dataclass(frozen=True, slots=True)
class ScenarioComparison:
    baseline: Rollout
    scenario: Rollout
    baseline_kpis: KPIDistribution
    scenario_kpis: KPIDistribution
    median_differences: dict[str, float]
    on_time_difference_bounds: tuple[float, float] | None


def compare_scenario(
    simulator: Simulator,
    query: Query,
    scenario: Scenario,
    *,
    config: RolloutConfig | None = None,
    deadline: DeadlineRule | None = None,
    cost: CostRule | None = None,
) -> ScenarioComparison:
    config = config or RolloutConfig(seed=0)
    baseline = simulator.run(query, config)
    alternative = simulator.run(query, config, scenario=scenario)
    level = simulator.forecaster.level
    original_kpis = predicted_kpis(
        query, baseline, deadline=deadline, cost=cost, level=level
    )
    scenario_kpis = predicted_kpis(
        query, alternative, deadline=deadline, cost=cost, level=level
    )
    differences = {}
    for key in (
        "remaining_time",
        "trace_duration",
        "verified_lead_time",
        "rework_count",
        "cost",
    ):
        before, after = getattr(original_kpis, key), getattr(scenario_kpis, key)
        if before is not None and after is not None:
            differences[key] = after.median - before.median
    before, after = original_kpis.on_time_bounds, scenario_kpis.on_time_bounds
    bounds = (after[0] - before[1], after[1] - before[0]) if before and after else None
    return ScenarioComparison(
        baseline, alternative, original_kpis, scenario_kpis, differences, bounds
    )
