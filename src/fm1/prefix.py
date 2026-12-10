"""Exact prefix states. Targets and suffix references live outside the state."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from itertools import pairwise
from statistics import median

from .business import FieldSpec, Observed, observe_fields
from .records import Case, Event, Marker, Query, Token

WINDOW = 8
EMPTY_SEQUENCE = sha256(b"").digest()


def token_data(token: Token) -> list:
    return (
        ["marker", token.value] if isinstance(token, Marker) else ["activity", *token]
    )


def ngram_key(*tokens: Token) -> str:
    return json.dumps(
        [token_data(token) for token in tokens],
        separators=(",", ":"),
        ensure_ascii=False,
    )


def seconds(start: datetime, end: datetime, valid: bool = True) -> float | None:
    if not valid or end < start:
        return None
    return (end - start).total_seconds()


@dataclass(frozen=True, slots=True)
class Prefix:
    process_key: str
    count: int
    progress: float
    sequence_hash: bytes
    recent: tuple[Token, ...]
    activity_mask: tuple[bool, ...]
    suffixes: tuple[tuple[Token, ...], ...]
    ngrams: Mapping[str, int]
    repeats: int
    gaps: tuple[float | None, ...]
    gap_mask: tuple[bool, ...]
    age: float | None
    age_anchor: str | None
    median_gap: float | None
    calendar: tuple[float, float] | None
    business: Mapping[str, Observed]
    anchor: datetime | None
    idle: float | None = None

    @property
    def sequence(self) -> tuple[Token, ...]:
        return tuple(
            token for token, valid in zip(self.recent, self.activity_mask) if valid
        )

    @property
    def state_token(self) -> Token:
        return self.recent[-1] if self.count else Marker.START


class Encoder:
    def __init__(self, fields: Sequence[FieldSpec] = (), *, calendar: bool = False):
        self.fields = tuple(fields)
        if len({field.name for field in fields}) != len(fields):
            raise ValueError("Business feature mappings must have unique names")
        self.calendar = calendar

    def encode(self, query: Query) -> Prefix:
        last = query.events[-1] if query.events else None
        if last:
            as_of = max(last.time, max(event.available_at for event in query.events))
        elif (
            query.case.start_known_at is not None
            and query.case.start_known_at <= query.cutoff
        ):
            as_of = query.case.start_known_at
        else:
            as_of = query.cutoff
        previous = None
        state = None
        if not query.events:
            return self.state(
                query.case,
                (),
                as_of,
                cutoff=query.cutoff,
                complete_cutoff=query.complete_cutoff,
            )
        # Compute rolling counters and the hash in one pass, then encode the
        # recent window and explicitly mapped values once at the final anchor.
        for event in query.events:
            state = _extend(state, event.activity, previous)
            previous = event.activity
        return self.state(
            query.case,
            query.events,
            as_of,
            sequence_state=state,
            cutoff=query.cutoff,
            complete_cutoff=query.complete_cutoff,
        )

    def state(
        self,
        case: Case,
        events: Sequence[Event],
        as_of: datetime,
        *,
        sequence_state: _SequenceState | None = None,
        cutoff: datetime | None = None,
        complete_cutoff: bool = True,
    ) -> Prefix:
        count = len(events)
        last = events[-1] if events else None
        start = (
            case.start
            if (
                case.start is not None
                and case.start_known_at is not None
                and case.start_known_at <= as_of
            )
            else None
        )
        if last:
            anchor = last.time
            first = events[0]
            age_anchor = (
                "verified_start" if start is not None else "first_observed_event"
            )
            age = seconds(
                start or first.time,
                anchor,
                last.time_valid and (start is not None or first.time_valid),
            )
        else:
            anchor = start
            age_anchor = "verified_start" if start is not None else None
            age = 0.0 if start is not None else None

        if sequence_state is None:
            previous = None
            for event in events:
                sequence_state = _extend(sequence_state, event.activity, previous)
                previous = event.activity
        if sequence_state is None:
            sequence_state = _SequenceState(EMPTY_SEQUENCE, Counter(), 0)
        recent_events = events[-WINDOW:]
        sequence = tuple(event.activity for event in recent_events)
        gaps = [
            seconds(a.time, b.time, a.time_valid and b.time_valid)
            for a, b in pairwise(recent_events)
        ]
        observed = [gap for gap in gaps if gap is not None]
        layout = (Marker.PAD,) * (WINDOW - len(sequence)) + sequence
        gap_layout = (None,) * (WINDOW - 1 - len(gaps)) + tuple(gaps)
        calendar = None
        if (
            self.calendar
            and last
            and last.time_valid
            and last.local_time
            and last.local_time.tzinfo
        ):
            local = last.local_time
            angle = (
                2
                * math.pi
                * (
                    local.weekday() * 24
                    + local.hour
                    + local.minute / 60
                    + local.second / 3600
                )
                / 168
            )
            calendar = math.sin(angle), math.cos(angle)
        idle = None
        if complete_cutoff and cutoff is not None and anchor is not None:
            idle = seconds(anchor, cutoff, last is None or last.time_valid)
        return Prefix(
            case.process_key,
            count,
            math.log1p(count),
            sequence_state.digest,
            layout,
            tuple(token != Marker.PAD for token in layout),
            tuple(sequence[-width:] for width in range(1, min(3, count) + 1)),
            dict(sequence_state.counts),
            sequence_state.repeats,
            gap_layout,
            tuple(gap is not None for gap in gap_layout),
            age,
            age_anchor,
            median(observed) if observed else None,
            calendar,
            observe_fields(case, events, anchor, as_of, self.fields),
            anchor,
            idle,
        )


@dataclass(slots=True)
class _SequenceState:
    digest: bytes
    counts: Counter[str]
    repeats: int


def _extend(
    state: _SequenceState | None, token: Token, previous: Token | None
) -> _SequenceState:
    if state is None:
        state = _SequenceState(EMPTY_SEQUENCE, Counter(), 0)
    key = ngram_key(token)
    state.digest = sha256(state.digest + key.encode()).digest()
    state.counts[key] += 1
    if previous is not None:
        state.counts[ngram_key(previous, token)] += 1
        state.repeats += previous == token
    return state


@dataclass(frozen=True, slots=True)
class Continuation:
    case: Case
    next_index: int

    @property
    def event(self) -> Event | None:
        return (
            self.case.events[self.next_index]
            if self.next_index < len(self.case.events)
            else None
        )

    @property
    def suffix(self) -> tuple[Event, ...]:
        return self.case.events[self.next_index :]


@dataclass(frozen=True, slots=True)
class Anchor:
    prefix: Prefix
    activity: Token
    delay: float | None
    ref: Continuation


def case_anchors(case: Case, encoder: Encoder) -> tuple[Anchor, ...]:
    """Build the START state and observed anchors of one completed case."""
    closure = case.closure
    if closure is None:
        return ()
    events = case.events
    first = events[0] if events else None
    start_as_of = (
        case.start_known_at
        if (
            case.start is not None
            and case.start_known_at is not None
            and (first is None or case.start_known_at <= first.time)
        )
        else (first.time if first is not None else closure.time)
    )
    start_state = encoder.state(case, (), start_as_of)
    start = start_state.anchor
    first_wait = (
        seconds(
            start,
            first.time if first else closure.time,
            (first.time_valid if first else closure.time_valid),
        )
        if start is not None
        else None
    )
    rows = [
        Anchor(
            start_state,
            first.activity if first else Marker.END,
            first_wait,
            Continuation(case, 0),
        )
    ]
    sequence_state = None
    prefix_events: list[Event] = []
    preceding_availability = None
    for index, event in enumerate(events):
        previous = events[index - 1].activity if index else None
        sequence_state = _extend(sequence_state, event.activity, previous)
        prefix_events.append(event)
        as_of = max(event.time, event.available_at)
        if preceding_availability is None or preceding_availability <= as_of:
            prefix = encoder.state(
                case, prefix_events, as_of, sequence_state=sequence_state
            )
        else:
            visible = [
                earlier for earlier in prefix_events if earlier.available_at <= as_of
            ]
            prefix = encoder.state(case, visible, as_of)
        next_event = events[index + 1] if index + 1 < len(events) else None
        target_time = next_event.time if next_event else closure.time
        target_valid = next_event.time_valid if next_event else closure.time_valid
        rows.append(
            Anchor(
                prefix,
                next_event.activity if next_event else Marker.END,
                seconds(event.time, target_time, event.time_valid and target_valid),
                Continuation(case, index + 1),
            )
        )
        preceding_availability = max(
            preceding_availability or event.available_at, event.available_at
        )
    return tuple(rows)
