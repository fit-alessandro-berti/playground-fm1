"""Process-local event records and point-in-time queries."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Mapping, TypeAlias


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

    @property
    def order(self) -> tuple[datetime, int]:
        return self.time, self.ordinal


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
        return max(self.closure.available_at, max(
            (event.available_at for event in self.events), default=self.closure.time,
        ))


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
        if cutoff is None or cutoff != case.start or (
            case.start_known_at is None or case.start_known_at > cutoff
        ):
            raise ValueError("A START watermark requires a verified start visible at initiation")
        query = cls.from_case(case, cutoff)
        if any(event.time < cutoff for event in query.events):
            raise ValueError("A START watermark cannot follow observed events")
        return cls(case, cutoff, (), -1)

    @classmethod
    def from_case(
        cls, case: Case, cutoff: datetime, *, ordinal: int | None = None,
        complete_cutoff: bool = True,
    ) -> Query:
        reference = case.events[0].time if case.events else case.start
        if reference is None and case.closure:
            reference = case.closure.time
        if reference is not None and (reference.tzinfo is None) != (cutoff.tzinfo is None):
            raise ValueError("Cutoff and event times must use the same clock")
        if ordinal is not None and not any(
            event.ordinal == ordinal and event.time == cutoff and event.available_at <= cutoff
            for event in case.events
        ):
            raise ValueError("The ordinal must identify a visible event at the cutoff")
        events = tuple(event for event in case.events if (
            event.available_at <= cutoff
            and (event.time < cutoff or (
                event.time == cutoff and (ordinal is None or event.ordinal <= ordinal)
            ))
        ))
        return cls(case, cutoff, events, ordinal, complete_cutoff)
