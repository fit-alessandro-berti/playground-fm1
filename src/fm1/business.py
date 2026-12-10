"""Allowlisted business features and context-fitted typed distances."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from statistics import median
from typing import Literal

import numpy as np

from .records import Activity, Attribute, Case, Event

SemanticType = Literal["number", "category", "boolean", "deadline", "duration"]


@dataclass(frozen=True, slots=True)
class FieldSpec:
    scope: Literal["event", "trace"]
    key: str
    semantic_type: SemanticType
    known_from: Literal["observed", "mapped", "start", "first_event"] = "observed"
    update_rule: Literal[
        "anchor", "latest", "median", "count", "age", "change", "handoff", "history"
    ] = "anchor"
    feature_role: Literal["match", "service", "scenario", "kpi"] = "match"
    unit: str | None = None
    multiplier: float = 1.0
    transform: Literal["linear", "log", "signed_log"] = "linear"
    transform_scale: float = 1.0
    same_activity: bool = True
    use_default: bool = False
    required_in_rollout: bool = False
    known_time_key: str | None = None

    def __post_init__(self):
        if self.scope not in {"trace", "event"}:
            raise ValueError("Business fields need trace or event scope")
        if self.semantic_type not in {
            "number",
            "category",
            "boolean",
            "deadline",
            "duration",
        }:
            raise ValueError("Unknown business field semantic type")
        if self.known_from not in {"observed", "mapped", "start", "first_event"}:
            raise ValueError("Unknown business field provenance")
        if self.update_rule not in {
            "anchor",
            "latest",
            "median",
            "count",
            "age",
            "change",
            "handoff",
            "history",
        }:
            raise ValueError("Unknown business field update rule")
        if not (math.isfinite(self.multiplier) and self.multiplier > 0):
            raise ValueError("Field multiplier must be finite and positive")
        if not (math.isfinite(self.transform_scale) and self.transform_scale > 0):
            raise ValueError("Field transform_scale must be finite and positive")
        if self.scope == "trace" and self.update_rule not in {"anchor", "latest"}:
            raise ValueError("Trace fields hold a point-in-time value")
        if self.known_time_key is not None and self.scope != "event":
            raise ValueError(
                "Map trace known-from timestamps in ImportPolicy.trace_known_keys"
            )
        if self.update_rule in {"median", "change"} and self.semantic_type not in {
            "number",
            "duration",
        }:
            raise ValueError("Median and change require a numeric field")
        if self.update_rule == "history" and self.semantic_type not in {
            "category",
            "boolean",
        }:
            raise ValueError("History requires a categorical field")

    @property
    def name(self) -> str:
        return f"{self.scope}.{self.key}.{self.update_rule}"

    @property
    def numeric(self) -> bool:
        if self.update_rule in {"count", "age"}:
            return True
        if self.update_rule in {"handoff", "history"}:
            return False
        return self.semantic_type in {"number", "duration", "deadline"}


@dataclass(frozen=True, slots=True)
class Observed:
    value: object = None
    observed: bool = False
    provenance: str = "missing"
    activity: Activity | None = None
    resolution: str | None = None


def _scalar(
    attribute: Attribute | None, spec: FieldSpec, anchor: datetime | None
) -> Observed:
    if attribute is None or (not attribute.present and not spec.use_default):
        return Observed()
    value = attribute.value
    resolution = None
    if spec.semantic_type == "boolean":
        if isinstance(value, str) and value.casefold() in {"true", "false", "0", "1"}:
            value = value.casefold() in {"true", "1"}
        if not isinstance(value, bool):
            return Observed()
    elif spec.semantic_type in {"number", "duration"}:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return Observed()
        value = float(value) * spec.multiplier
        if not math.isfinite(value) or (spec.semantic_type == "duration" and value < 0):
            return Observed()
    elif spec.semantic_type == "deadline":
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except ValueError:
                return Observed()
        if not isinstance(value, datetime) or anchor is None:
            return Observed()
        if (value.tzinfo is None) != (anchor.tzinfo is None):
            return Observed()
        resolution = (
            "date" if attribute.raw and len(attribute.raw) == 10 else "timestamp"
        )
        value = (value - anchor).total_seconds()
    elif isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return Observed()
        value = (type(value).__name__, value)
    else:
        return Observed()
    return Observed(
        value,
        True,
        "explicit" if attribute.present else "mapped_default",
        resolution=resolution,
    )


def _trace_value(
    case: Case,
    spec: FieldSpec,
    events: Sequence[Event],
    anchor: datetime | None,
    as_of: datetime,
) -> Observed:
    known = case.known_from.get(spec.key)
    if known is None and spec.known_from == "start":
        known = case.start_known_at
    if known is None and spec.known_from == "first_event" and events:
        known = max(events[0].time, events[0].available_at)
    if known is None or known > as_of:
        return Observed()
    return _scalar(case.attributes.get(spec.key), spec, anchor)


def _event_value(
    events: Sequence[Event],
    spec: FieldSpec,
    anchor: datetime | None,
    as_of: datetime,
) -> Observed:
    if not events:
        return Observed()
    last = events[-1]

    def read(event: Event) -> Observed:
        if spec.known_time_key:
            attribute = event.attributes.get(spec.known_time_key)
            known = attribute.value if attribute else None
            if (
                not isinstance(known, datetime)
                or (known.tzinfo is None) != (as_of.tzinfo is None)
                or known > as_of
            ):
                return Observed()
        return _scalar(event.attributes.get(spec.key), spec, anchor)

    rule = spec.update_rule
    if rule == "anchor":
        value = read(last)
        if not value.observed:
            return value
        return Observed(
            value.value, True, value.provenance, last.activity, value.resolution
        )
    if rule == "latest":
        for event in reversed(events):
            value = read(event)
            if value.observed:
                provenance = value.provenance if event is last else "carried"
                return Observed(
                    value.value, True, provenance, event.activity, value.resolution
                )
        return Observed()

    candidates = events[-8:] if rule in {"median", "count", "history"} else events
    if rule == "handoff":
        candidates = events[-2:]
    values = [(event, read(event)) for event in candidates]
    observed = [(event, value) for event, value in values if value.observed]
    if rule == "count":
        return Observed(float(len(observed)), True, "count", last.activity)
    if rule == "handoff":
        if len(observed) != 2:
            return Observed()
        return Observed(observed[0][1].value != observed[1][1].value, True, "handoff")
    if rule == "history":
        if not observed:
            return Observed()
        return Observed(
            tuple(value.value if value.observed else None for _, value in values),
            True,
            "history",
        )
    if spec.same_activity:
        observed = [
            (event, value)
            for event, value in observed
            if event.activity == last.activity
        ]
    if not observed:
        return Observed()
    if rule == "median":
        return Observed(
            median(value.value for _, value in observed), True, "window", last.activity
        )
    if rule == "age":
        event, _ = observed[-1]
        if not (event.time_valid and last.time_valid):
            return Observed()
        return Observed(
            (last.time - event.time).total_seconds(), True, "update_age", event.activity
        )
    if len(observed) < 2:
        return Observed()
    return Observed(
        observed[-1][1].value - observed[-2][1].value, True, "change", last.activity
    )


def observe_fields(
    case: Case,
    events: Sequence[Event],
    anchor: datetime | None,
    as_of: datetime,
    specs: Sequence[FieldSpec],
) -> dict[str, Observed]:
    return {
        spec.name: _trace_value(case, spec, events, anchor, as_of)
        if spec.scope == "trace"
        else _event_value(events, spec, anchor, as_of)
        for spec in specs
    }


def _transformed(value: float, spec: FieldSpec) -> float | None:
    if spec.update_rule in {"count", "age"} or spec.transform == "linear":
        return value
    if spec.transform == "signed_log":
        return math.copysign(math.log1p(abs(value) / spec.transform_scale), value)
    return math.log1p(value / spec.transform_scale) if value >= 0 else None


ScaleKey = tuple[str, Activity | None]


@dataclass(frozen=True, slots=True)
class Gower:
    specs: tuple[FieldSpec, ...]
    scales: Mapping[ScaleKey, tuple[float, float]]

    @classmethod
    def fit(
        cls, specs: Sequence[FieldSpec], rows: Collection[Mapping[str, Observed]]
    ) -> Gower:
        specs = tuple(spec for spec in specs if spec.feature_role == "match")
        scales: dict[ScaleKey, tuple[float, float]] = {}
        for spec in specs:
            if not spec.numeric:
                continue
            by_activity: dict[Activity | None, list[float]] = {}
            for row in rows:
                value = row.get(spec.name, Observed())
                if (
                    value.observed
                    and (converted := _transformed(value.value, spec)) is not None
                ):
                    activity = value.activity if spec.same_activity else None
                    by_activity.setdefault(activity, []).append(converted)
            for activity, values in by_activity.items():
                lo, q1, center, q3, hi = np.percentile(values, [5, 25, 50, 75, 95])
                spread = float(q3 - q1) or float(hi - lo)
                if spread > 0:
                    scales[spec.name, activity] = float(center), spread
        return cls(specs, scales)

    def compare(
        self,
        left: Mapping[str, Observed],
        right: Mapping[str, Observed],
    ) -> tuple[float | None, float]:
        distances = []
        covered = 0.0
        available = 0
        for spec in self.specs:
            a = left.get(spec.name, Observed())
            b = right.get(spec.name, Observed())
            if not (a.observed or b.observed):
                continue
            activity = (
                (a.activity if a.observed else b.activity)
                if spec.same_activity
                else None
            )
            scale = self.scales.get((spec.name, activity))
            if spec.numeric and scale is None:
                continue
            available += 1
            if (
                not a.observed
                or not b.observed
                or a.resolution != b.resolution
                or (spec.same_activity and a.activity != b.activity)
            ):
                continue
            if spec.update_rule == "history":
                width = max(len(a.value), len(b.value))
                left_history = (None,) * (width - len(a.value)) + a.value
                right_history = (None,) * (width - len(b.value)) + b.value
                pairs = list(zip(left_history, right_history))
                shared = [(x, y) for x, y in pairs if x is not None and y is not None]
                if shared:
                    distances.append(sum(x != y for x, y in shared) / len(shared))
                    covered += len(shared) / sum(
                        x is not None or y is not None for x, y in pairs
                    )
                continue
            if not spec.numeric:
                distances.append(float(a.value != b.value))
                covered += 1
                continue
            x, y = _transformed(a.value, spec), _transformed(b.value, spec)
            if x is None or y is None:
                continue
            center, spread = scale
            standardized = [max(-3.0, min(3.0, (v - center) / spread)) for v in (x, y)]
            distances.append(abs(standardized[0] - standardized[1]) / 6)
            covered += 1
        return (
            sum(distances) / len(distances) if distances else None,
            covered / available if available else 0.0,
        )


# Source-local candidates with observable event-time provenance. Trace
# mappings whose historical availability needs verification are opt-in below.
_LOCAL_FIELDS = {
    "00001_o2c": (
        FieldSpec("event", "amount", "number", unit="source amount", transform="log"),
        FieldSpec(
            "event",
            "org:resource",
            "category",
            update_rule="handoff",
            same_activity=False,
        ),
    ),
    "00002_hire2retire": (FieldSpec("event", "org:role", "category"),),
    "00009_p2p": (FieldSpec("event", "role", "category"),),
    "bpic2020_request_for_payment": (FieldSpec("event", "org:role", "category"),),
    "production": (
        FieldSpec("event", "work_order:quantity", "number", unit="pieces"),
        FieldSpec(
            "event",
            "duration:minutes",
            "duration",
            unit="seconds",
            multiplier=60,
            feature_role="service",
        ),
    ),
}

_TRACE_CANDIDATES = {
    "00002_hire2retire": (("case_type", "category", None), ("era", "category", None)),
    "00005_offer2accept": (("case:priority", "category", None),),
    "00012_camp2lead": (
        ("budget_limit", "number", "source amount"),
        ("deadline_hours", "number", "hours"),
    ),
    "bpic2020_request_for_payment": (
        ("RequestedAmount", "number", "source amount"),
        ("Cost Type", "category", None),
    ),
}


def local_fields(
    process: str, *, verified_at: Mapping[str, str] | None = None
) -> tuple[FieldSpec, ...]:
    """Get reviewed local fields; trace availability must be declared per key."""
    declared = verified_at or {}
    return _LOCAL_FIELDS.get(process, ()) + tuple(
        FieldSpec(
            "trace",
            key,
            kind,
            known_from=declared[key],
            unit=unit,
            transform="log" if kind == "number" else "linear",
            feature_role="kpi" if key == "deadline_hours" else "match",
        )
        for key, kind, unit in _TRACE_CANDIDATES.get(process, ())
        if key in declared
    )
