"""Joint forward simulation with frozen history and explicit censoring."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Literal

import numpy as np

from .forecast import Forecast, Forecaster, Interval, JointSample, interval
from .index import Selector, Snapshot
from .prefix import Anchor, Prefix, seconds
from .records import Attribute, Attributes, Case, Event, Marker, Query, Token

Stop = Literal[
    "completed",
    "time_cap",
    "event_cap",
    "unsupported",
    "missing_timing",
    "missing_inputs",
    "unresolved_tail",
]


@dataclass(frozen=True, slots=True)
class Step:
    activity: Token
    wait: float | None
    attributes: Attributes = field(default_factory=dict)
    source_time: datetime | None = None

    def __post_init__(self):
        if self.activity != Marker.END and not isinstance(self.activity, tuple):
            raise ValueError("A simulated step must be an activity or END")
        if self.wait is not None and (not math.isfinite(self.wait) or self.wait < 0):
            raise ValueError("Simulated waits must be finite and nonnegative")


Rule = Callable[[Prefix, Step], Step]


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    condition: Selector | None = None
    rule: Rule | None = None
    condition_each_step: bool = False


@dataclass(frozen=True, slots=True)
class RolloutConfig:
    paths: int = 200
    max_events: int = 100
    horizon_seconds: float = 30 * 24 * 3600
    seed: int | None = None

    def __post_init__(self):
        if self.paths < 1 or self.max_events < 1:
            raise ValueError("Rollout path and event counts must be positive")
        if not math.isfinite(self.horizon_seconds) or self.horizon_seconds < 0:
            raise ValueError("Rollout horizon must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class SimulatedEvent:
    activity: Token
    wait: float | None
    time: datetime | None
    attributes: Attributes


@dataclass(frozen=True, slots=True)
class Path:
    suffix: tuple[SimulatedEvent, ...]
    stop: Stop
    elapsed: float
    completion: datetime | None

    @property
    def completed(self) -> bool:
        return self.stop == "completed"


@dataclass(frozen=True, slots=True)
class Rollout:
    cutoff: datetime
    paths: tuple[Path, ...]
    horizon_seconds: float
    absolute_time: bool
    first: Forecast
    duration_kpi: str

    @property
    def stops(self) -> dict[str, int]:
        return dict(Counter(path.stop for path in self.paths))

    @property
    def completion_probability(self) -> float:
        return sum(path.completed for path in self.paths) / len(self.paths)

    @property
    def unresolved_share(self) -> float:
        return 1 - self.completion_probability

    def remaining_time(self, *, level: float = 0.9) -> Interval | None:
        resolved = [path.elapsed for path in self.paths if path.completed]
        return interval(resolved, [1.0] * len(resolved), level)

    def remaining_time_bounds(self, *, level: float = 0.9) -> tuple[Interval, Interval]:
        """Empirical completion-time quantile bounds including censored paths."""
        lower = [path.elapsed for path in self.paths]
        upper = [path.elapsed if path.completed else math.inf for path in self.paths]
        weights = [1.0] * len(lower)
        return interval(lower, weights, level), interval(upper, weights, level)

    def completion_dates(
        self,
        *,
        level: float = 0.9,
    ) -> tuple[datetime, datetime, datetime] | None:
        elapsed = self.remaining_time(level=level)
        if elapsed is None or not self.absolute_time:
            return None
        return tuple(
            self.cutoff + timedelta(seconds=seconds)
            for seconds in (elapsed.median, elapsed.lower, elapsed.upper)
        )

    def completion_date_bounds(self, *, level: float = 0.9) -> tuple | None:
        """Return date quantile bounds with None for an unbounded endpoint."""
        if not self.absolute_time:
            return None
        return tuple(
            tuple(
                self.cutoff + timedelta(seconds=value) if math.isfinite(value) else None
                for value in (bound.median, bound.lower, bound.upper)
            )
            for bound in self.remaining_time_bounds(level=level)
        )

    def deadline_bounds(self, deadline: datetime) -> tuple[float, float]:
        elapsed = (deadline - self.cutoff).total_seconds()
        if elapsed < 0:
            return 0.0, 0.0
        on_time = sum(path.completed and path.elapsed <= elapsed for path in self.paths)
        unknown = sum(
            not path.completed
            and (
                path.elapsed < elapsed
                or (path.elapsed == elapsed and path.stop != "time_cap")
            )
            for path in self.paths
        )
        return on_time / len(self.paths), (on_time + unknown) / len(self.paths)


def _sample_step(sample: JointSample) -> Step:
    event = sample.anchor.ref.event
    return Step(
        sample.activity,
        sample.wait,
        event.attributes if event else {},
        event.time if event else None,
    )


def _historical_tail(anchor: Anchor):
    reference = anchor.ref
    case = reference.case
    for index in range(reference.next_index + 1, len(case.events) + 1):
        previous = case.events[index - 1]
        if index < len(case.events):
            event = case.events[index]
            yield Step(
                event.activity,
                seconds(
                    previous.time, event.time, previous.time_valid and event.time_valid
                ),
                event.attributes,
                event.time,
            )
        else:
            closure = case.closure
            yield Step(
                Marker.END,
                seconds(
                    previous.time,
                    closure.time,
                    previous.time_valid and closure.time_valid,
                ),
            )


class Simulator:
    def __init__(self, forecaster: Forecaster):
        self.forecaster = forecaster

    def run(
        self,
        query: Query,
        config: RolloutConfig | None = None,
        *,
        scenario: Scenario | None = None,
    ) -> Rollout:
        options = config or RolloutConfig()
        index = self.forecaster.index
        if query.case.process_key != index.log.process_key:
            raise ValueError("Query and history must belong to the same process")
        condition = scenario.condition if scenario else None
        root = index.encoder.encode(query)
        available = index.snapshot(
            query.cutoff, exclude=query.case.key, condition=condition
        )
        first = self.forecaster.predict_prefix(query, root, available)
        snapshot = (
            available
            if condition is None or scenario.condition_each_step
            else index.snapshot(
                query.cutoff,
                exclude=query.case.key,
            )
        )
        simulated_case = self._observed_case(query)
        rng = np.random.default_rng(options.seed)
        first_weights = np.array([sample.probability for sample in first.samples])
        draws = (
            [
                first.samples[i]
                for i in rng.choice(
                    len(first_weights),
                    size=options.paths,
                    p=first_weights / first_weights.sum(),
                )
            ]
            if len(first_weights)
            else [None] * options.paths
        )
        paths = tuple(
            self._tail_path((), 0.0, first, options)
            if (first.unresolved_tail and rng.random() < first.unresolved_tail)
            else self._path(
                query,
                simulated_case,
                root,
                first,
                draw,
                snapshot,
                options,
                scenario,
                rng,
            )
            for draw in draws
        )
        return Rollout(
            query.cutoff,
            paths,
            options.horizon_seconds,
            index.log.absolute_time and first.absolute_origin is not None,
            first,
            index.log.duration_kpi,
        )

    def _path(
        self,
        root_query: Query,
        simulated_case: Case,
        root: Prefix,
        first: Forecast,
        sample: JointSample | None,
        snapshot: Snapshot,
        config: RolloutConfig,
        scenario: Scenario | None,
        rng: np.random.Generator,
    ) -> Path:
        cutoff = root_query.cutoff
        events = list(root_query.events)
        suffix: list[SimulatedEvent] = []
        prefix = root
        start = cutoff if first.timing_reference == "cutoff" else root.anchor
        now = start
        elapsed = 0.0
        replay = self.forecaster.estimator == "suffix_replay"
        if sample is None:
            return Path((), "unsupported", 0.0, None)
        tail = iter(_historical_tail(sample.anchor)) if replay else iter(())
        step = _sample_step(sample)
        while True:
            if scenario and scenario.rule:
                step = scenario.rule(prefix, step)
            if step.wait is None or now is None:
                suffix.append(
                    SimulatedEvent(step.activity, None, None, step.attributes)
                )
                return Path(tuple(suffix), "missing_timing", elapsed, None)
            next_elapsed = (now - cutoff).total_seconds() + step.wait
            if next_elapsed < 0:
                suffix.append(
                    SimulatedEvent(step.activity, None, None, step.attributes)
                )
                return Path(tuple(suffix), "missing_timing", elapsed, None)
            if next_elapsed > config.horizon_seconds:
                return Path(tuple(suffix), "time_cap", config.horizon_seconds, None)
            instant = now + timedelta(seconds=step.wait)
            attributes = self._project_attributes(step, instant)
            elapsed = next_elapsed
            suffix.append(SimulatedEvent(step.activity, step.wait, instant, attributes))
            if step.activity == Marker.END:
                return Path(tuple(suffix), "completed", elapsed, instant)
            if len(suffix) == config.max_events:
                return Path(tuple(suffix), "event_cap", elapsed, None)
            ordinal = max((event.ordinal for event in events), default=-1) + 1
            event = Event(
                root_query.case.process_key,
                root_query.case.key,
                ordinal,
                step.activity,
                instant,
                instant,
                attributes,
                (root_query.case.process_key, root_query.case.key, ordinal),
                local_time=self._local_time(instant, sample, events),
            )
            events.append(event)
            query = Query(simulated_case, instant, tuple(events), ordinal)
            prefix = self.forecaster.index.encoder.encode(query)
            required_missing = any(
                spec.required_in_rollout and not prefix.business[spec.name].observed
                for spec in self.forecaster.index.encoder.fields
            )
            if required_missing:
                return Path(tuple(suffix), "missing_inputs", elapsed, None)
            now = instant
            if replay:
                step = next(tail, None)
                if step is None:
                    return Path(tuple(suffix), "unsupported", elapsed, None)
            else:
                forecast = self.forecaster.predict_prefix(
                    query,
                    prefix,
                    snapshot,
                    history_cutoff=root_query.cutoff,
                )
                sample = forecast.draw(rng)
                if sample is None:
                    if forecast.unresolved_tail:
                        return self._tail_path(tuple(suffix), elapsed, forecast, config)
                    return Path(tuple(suffix), "unsupported", elapsed, None)
                step = _sample_step(sample)

    def _observed_case(self, query: Query) -> Case:
        case = query.case
        start_known = (
            case.start_known_at is not None and case.start_known_at <= query.cutoff
        )
        known = {
            key: time for key, time in case.known_from.items() if time <= query.cutoff
        }
        for spec in self.forecaster.index.encoder.fields:
            if spec.scope != "trace" or spec.key in case.known_from:
                continue
            if spec.known_from == "start" and start_known:
                known[spec.key] = case.start_known_at
            if spec.known_from == "first_event" and query.events:
                first = query.events[0]
                known[spec.key] = max(first.time, first.available_at)
        attributes = {
            key: value for key, value in case.attributes.items() if key in known
        }
        return Case(
            case.process_key,
            case.key,
            query.events,
            attributes,
            known,
            case.start if start_known else None,
            case.start_known_at if start_known else None,
        )

    def _project_attributes(self, step: Step, instant: datetime) -> Attributes:
        if step.source_time is None or step.activity == Marker.END:
            return step.attributes
        attributes = dict(step.attributes)
        shift = instant - step.source_time
        for spec in self.forecaster.index.encoder.fields:
            if spec.scope != "event":
                continue
            keys = [spec.key] if spec.semantic_type == "deadline" else []
            if spec.known_time_key:
                keys.append(spec.known_time_key)
            for key in set(keys) & step.attributes.keys():
                source = step.attributes[key]
                value = source.value
                if isinstance(value, datetime) and (value.tzinfo is None) == (
                    instant.tzinfo is None
                ):
                    attributes[key] = replace(source, value=value + shift)
        return attributes

    @staticmethod
    def _tail_path(
        suffix: tuple[SimulatedEvent, ...],
        elapsed: float,
        forecast: Forecast,
        config: RolloutConfig,
    ) -> Path:
        through = elapsed + (forecast.tail_through or 0)
        if through >= config.horizon_seconds:
            return Path(suffix, "time_cap", config.horizon_seconds, None)
        return Path(suffix, "unresolved_tail", through, None)

    def _local_time(
        self,
        instant: datetime,
        sample: JointSample | None,
        events: list[Event],
    ) -> datetime | None:
        if instant.tzinfo is None:
            return None
        zone = self.forecaster.index.log.source_timezone
        if zone:
            from zoneinfo import ZoneInfo

            return instant.astimezone(ZoneInfo(zone))
        if events and events[-1].local_time:
            return instant.astimezone(events[-1].local_time.tzinfo)
        event = sample.anchor.ref.event if sample else None
        if event and event.local_time:
            return instant.astimezone(event.local_time.tzinfo)
        return None


def observed_value(
    name: str, value: object, *, activity: Token | None = None
) -> Selector:
    """Condition historical decision prefixes on an allowlisted observed value."""

    def condition(prefix: Prefix) -> bool:
        attribute = prefix.business.get(name)
        if (
            attribute is None
            or not attribute.observed
            or (activity is not None and prefix.state_token != activity)
        ):
            return False
        observed = attribute.value
        if isinstance(observed, bool) or isinstance(value, bool):
            return observed is value or observed == (type(value).__name__, value)
        return observed in (value, (type(value).__name__, value))

    return condition


def route(mapping: Mapping[Token, Token]) -> Rule:
    def rule(prefix: Prefix, step: Step) -> Step:
        activity = mapping.get(step.activity, step.activity)
        return step if activity == step.activity else Step(activity, step.wait)

    return rule


def rescale_wait(factor: float) -> Rule:
    if not math.isfinite(factor) or factor < 0:
        raise ValueError("Wait factor must be finite and nonnegative")

    def rule(prefix: Prefix, step: Step) -> Step:
        return replace(step, wait=None if step.wait is None else step.wait * factor)

    return rule


def assign_resource(key: str, value: str, *, activity: Token | None = None) -> Rule:
    def rule(prefix: Prefix, step: Step) -> Step:
        if step.activity == Marker.END or (
            activity is not None and step.activity != activity
        ):
            return step
        attributes = dict(step.attributes)
        attributes[key] = Attribute("event", key, "string", value, raw=value)
        return replace(step, attributes=attributes)

    return rule
