"""Shared temporal case splits and immutable benchmark forecast points."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from ..prefix import seconds
from ..records import Case, Log, Marker, Query, Token

Mode = Literal["start", "event", "clock", "idle"]
MODES: tuple[Mode, ...] = ("start", "event", "clock", "idle")


@dataclass(frozen=True, slots=True)
class CaseSplit:
    history: tuple[str, ...]
    evaluation: tuple[str, ...]


def _begin(case: Case) -> datetime | None:
    if case.events:
        return case.events[0].time
    return case.start or (case.closure.time if case.closure else None)


def case_split(log: Log, history_fraction: float = 0.7) -> CaseSplit:
    if not 0 < history_fraction < 1:
        raise ValueError("History fraction must be between zero and one")
    cases = [
        (begin, case.key, case)
        for case in log.cases.values()
        if (begin := _begin(case)) is not None
    ]
    cases.sort(key=lambda entry: (entry[0], entry[1]))
    complete = [entry for entry in cases if entry[2].closure is not None]
    if len(complete) < 2:
        return CaseSplit(tuple(key for _, key, _ in cases), ())
    chosen = min(len(complete) - 1, max(1, int(len(complete) * history_fraction)))
    evaluation = tuple(key for _, key, _ in complete[chosen:])
    held_out = set(evaluation)
    return CaseSplit(
        tuple(key for _, key, _ in cases if key not in held_out), evaluation
    )


def distributed(size: int, maximum: int | None) -> tuple[int, ...]:
    if maximum is None or size <= maximum:
        return tuple(range(size))
    if maximum < 1:
        raise ValueError("Sample limit must be positive")
    if maximum == 1:
        return (size // 2,)
    return tuple(i * (size - 1) // (maximum - 1) for i in range(maximum))


@dataclass(frozen=True, slots=True)
class ReplayPoint:
    query: Query
    mode: Mode
    target: Token
    wait: float | None
    target_index: int

    @property
    def tied(self) -> bool:
        return self.mode == "event" and self.wait == 0 and self.target != Marker.END

    def suffix(self, horizon: float) -> tuple[Token, ...]:
        case = self.query.case
        end = self.query.cutoff + timedelta(seconds=horizon)
        result = [
            event.activity
            for event in case.events[self.target_index :]
            if event.time <= end
        ]
        if case.closure.time <= end:
            result.append(Marker.END)
        return tuple(result)


def _point(case: Case, query: Query, kind: Mode, index: int) -> ReplayPoint:
    first = case.events[index] if index < len(case.events) else None
    last = query.events[-1] if query.events else None
    supported = first.time_valid if first else case.closure.time_valid
    if last:
        supported &= last.time_valid
    else:
        supported &= (
            case.start_known_at is not None and case.start_known_at <= query.cutoff
        )
    wait = seconds(query.cutoff, first.time if first else case.closure.time, supported)
    return ReplayPoint(
        query, kind, first.activity if first else Marker.END, wait, index
    )


def replay_points(
    log: Log,
    keys: Collection[str],
    *,
    anchors_per_case: int | None = None,
    modes: Collection[Mode] = MODES,
) -> tuple[ReplayPoint, ...]:
    if not set(modes) <= set(MODES):
        raise ValueError("Unknown replay mode")
    points = []
    for key in keys:
        case = log.cases[key]
        if case.closure is None:
            continue
        events = case.events
        if "start" in modes:
            first = events[0].time if events else case.closure.time
            cutoff = (
                max(case.start, case.start_known_at)
                if (
                    case.start is not None
                    and case.start_known_at is not None
                    and max(case.start, case.start_known_at) <= first
                )
                else first - timedelta(microseconds=1)
            )
            query = Query.from_case(case, cutoff)
            if not query.events:
                points.append(_point(case, query, "start", 0))
            elif cutoff == first and cutoff == case.start:
                query = Query.at_start(case, cutoff)
                points.append(_point(case, query, "start", 0))
        for index in distributed(len(events), anchors_per_case):
            event = events[index]
            if "event" in modes and event.available_at <= event.time:
                query = Query.from_case(case, event.time, ordinal=event.ordinal)
                points.append(_point(case, query, "event", index + 1))
            end = index + 1
            while end < len(events) and events[end].time == event.time:
                end += 1
            if end != index + 1:
                continue
            next_time = events[end].time if end < len(events) else case.closure.time
            if next_time <= event.time or event.available_at > event.time:
                continue
            if "clock" in modes:
                query = Query.from_case(case, event.time)
                points.append(_point(case, query, "clock", end))
            if "idle" in modes:
                cutoff = event.time + (next_time - event.time) / 2
                if event.time < cutoff < next_time:
                    query = Query.from_case(case, cutoff)
                    points.append(_point(case, query, "idle", end))
    return tuple(
        sorted(
            points,
            key=lambda point: (
                point.query.cutoff,
                point.query.case.key,
                point.mode,
                point.query.ordinal if point.query.ordinal is not None else -1,
            ),
        )
    )
