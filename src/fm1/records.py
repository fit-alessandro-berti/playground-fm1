"""Process-local event records and point-in-time queries."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import TypeAlias


class Marker(str, Enum):
    PAD = "PAD"
    START = "START"
    END = "END"


# Even a real label named END is a tuple, distinct from the reserved marker.
Activity: TypeAlias = tuple[str | None, ...]
Token: TypeAlias = Activity | Marker


@dataclass(frozen=True, slots=True)
class Attribute:
    scope: str
    key: str
    xes_type: str
    value: object
    present: bool = True
    raw: str | None = None
    children: tuple[Attribute, ...] = ()


Attributes: TypeAlias = Mapping[str, Attribute]


@dataclass(frozen=True, slots=True)
class Event:
    process_key: str
    case_key: str
    ordinal: int
    activity: Activity
    time: datetime
    available_at: datetime
    attributes: Attributes
    event_id: str | tuple[str, str, int]
    time_valid: bool = True
    local_time: datetime | None = None
    source_sequence: int | None = None

    @property
    def order(self) -> tuple[datetime, int, int]:
        return (
            self.time,
            self.ordinal if self.source_sequence is None else self.source_sequence,
            self.ordinal,
        )


@dataclass(frozen=True, slots=True)
class Closure:
    time: datetime
    available_at: datetime
    assumed: bool = False
    time_valid: bool = True


@dataclass(frozen=True, slots=True)
class Case:
    process_key: str
    key: str
    events: tuple[Event, ...]
    attributes: Attributes = field(default_factory=dict)
    known_from: Mapping[str, datetime] = field(default_factory=dict)
    start: datetime | None = None
    start_known_at: datetime | None = None
    closure: Closure | None = None

    @property
    def context_available_at(self) -> datetime | None:
        if self.closure is None:
            return None
        return max(
            self.closure.time,
            self.closure.available_at,
            max(
                (event.available_at for event in self.events),
                default=self.closure.time,
            ),
        )


@dataclass(frozen=True, slots=True)
class Log:
    process_key: str
    cases: Mapping[str, Case]
    source: str
    classifier: tuple[str, ...]
    clock: str
    source_timezone: str | None
    globals: Mapping[str, Attributes]
    attributes: Attributes
    availability_assumed: bool
    version: str

    @property
    def absolute_time(self) -> bool:
        return self.clock == "utc"

    @property
    def duration_kpi(self) -> str:
        closures = [case.closure for case in self.cases.values() if case.closure]
        if any(closure.assumed for closure in closures):
            return "time to recorded trace end"
        return "time to verified case closure"


@dataclass(frozen=True, slots=True)
class Query:
    case: Case
    cutoff: datetime
    events: tuple[Event, ...]
    ordinal: int | None = None
    complete_cutoff: bool = True

    @property
    def event_anchored(self) -> bool:
        return self.ordinal is not None

    @classmethod
    def at_start(cls, case: Case, cutoff: datetime | None = None) -> Query:
        """Take a verified START watermark before events tied with initiation."""
        cutoff = cutoff if cutoff is not None else case.start
        if (
            cutoff is None
            or cutoff != case.start
            or (case.start_known_at is None or case.start_known_at > cutoff)
        ):
            raise ValueError(
                "A START watermark requires a verified start visible at initiation"
            )
        query = cls.from_case(case, cutoff)
        if any(event.time < cutoff for event in query.events):
            raise ValueError("A START watermark cannot follow observed events")
        return cls(case, cutoff, (), -1)

    @classmethod
    def from_case(
        cls,
        case: Case,
        cutoff: datetime,
        *,
        ordinal: int | None = None,
        complete_cutoff: bool = True,
    ) -> Query:
        reference = case.events[0].time if case.events else case.start
        if reference is None and case.closure:
            reference = case.closure.time
        if reference is not None and (reference.tzinfo is None) != (
            cutoff.tzinfo is None
        ):
            raise ValueError("Cutoff and event times must use the same clock")
        watermark = None
        if ordinal is not None:
            watermark = next(
                (
                    event.order
                    for event in case.events
                    if (
                        event.ordinal == ordinal
                        and event.time == cutoff
                        and event.available_at <= cutoff
                    )
                ),
                None,
            )
            if watermark is None:
                raise ValueError(
                    "The ordinal must identify a visible event at the cutoff"
                )
        events = tuple(
            event
            for event in case.events
            if (
                event.available_at <= cutoff
                and (
                    event.time < cutoff
                    or (
                        event.time == cutoff
                        and (watermark is None or event.order <= watermark)
                    )
                )
            )
        )
        return cls(case, cutoff, events, ordinal, complete_cutoff)


def event_rows(log: Log) -> Iterator[dict[str, object]]:
    """Yield flattened event rows with canonical columns and scoped raw data."""
    for case in log.cases.values():
        for event in case.events:
            yield {
                "process_key": log.process_key,
                "case:concept:name": case.key,
                "concept:name": event.activity[0],
                "activity_key": event.activity,
                "time:timestamp": event.time,
                "available_at": event.available_at,
                "ordinal": event.ordinal,
                "source_sequence": event.source_sequence,
                "event_id": event.event_id,
                "time_valid": event.time_valid,
                "event_attributes": event.attributes,
                "trace_attributes": case.attributes,
                "trace_known_from": case.known_from,
            }
