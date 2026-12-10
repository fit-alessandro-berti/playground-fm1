"""Streaming XES import with explicit clock, availability and closure policy."""

from __future__ import annotations

import gzip
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

from .records import Attribute, Attributes, Case, Closure, Event, Log


@dataclass(frozen=True, slots=True)
class ImportPolicy:
    process_key: str | None = None
    source_timezone: str | None = None
    naive_wall_clock: bool = False
    complete_traces: bool | Collection[str] = False
    classifier: tuple[str, ...] | None = None
    availability_key: str | None = None
    sequence_key: str | None = None
    event_id_keys: tuple[str, ...] = ("event.id", "id")
    start_key: str | None = None
    start_known_key: str | None = None
    closure_key: str | None = None
    closure_flag_key: str | None = None
    closure_available_key: str | None = None
    trace_known_keys: Mapping[str, str] = field(default_factory=dict)
    use_global_defaults: frozenset[tuple[str, str]] = frozenset()


LIFECYCLE_LOGS = {"activities_of_daily_living", "bpic2013_incidents"}


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _boolean(raw: str) -> bool:
    match raw.casefold():
        case "true" | "1":
            return True
        case "false" | "0":
            return False
    raise ValueError(f"Invalid XES boolean {raw!r}")


def _date(raw: str) -> datetime:
    return datetime.fromisoformat(raw)


def _attribute(element: ET.Element, scope: str) -> Attribute:
    kind = _tag(element)
    raw = element.get("value")
    children = tuple(
        _attribute(child, scope)
        for group in element
        for child in ([group] if group.get("key") else group)
        if child.get("key") is not None
    )
    converters: dict[str, Callable] = {
        "date": _date,
        "int": int,
        "float": float,
        "boolean": _boolean,
    }
    try:
        value = converters[kind](raw) if kind in converters and raw is not None else raw
    except ValueError:
        # Keep malformed optional values inspectable. Required times are validated below.
        value = None
    if kind in {"list", "container"}:
        value = children
    return Attribute(scope, element.attrib["key"], kind, value, True, raw, children)


def _attributes(element: ET.Element, scope: str) -> dict[str, Attribute]:
    return {
        child.attrib["key"]: _attribute(child, scope)
        for child in element
        if child.get("key") is not None
    }


def _value(attributes: Attributes, key: str | None) -> object:
    attribute = attributes.get(key) if key else None
    return attribute.value if attribute else None


class _Clock:
    def __init__(self, policy: ImportPolicy):
        if policy.source_timezone and policy.naive_wall_clock:
            raise ValueError(
                "Choose either a source timezone or the offline wall-clock policy"
            )
        self.zone = ZoneInfo(policy.source_timezone) if policy.source_timezone else None
        self.wall = policy.naive_wall_clock
        self.mode: str | None = None

    def normalize(self, value: datetime | str) -> tuple[datetime, bool, datetime]:
        if isinstance(value, str):
            value = _date(value)
        local = value
        valid = True
        if value.tzinfo is None and self.zone:
            early = value.replace(tzinfo=self.zone, fold=0)
            late = value.replace(tzinfo=self.zone, fold=1)
            valid = (
                early.utcoffset() == late.utcoffset()
                and early.astimezone(UTC).astimezone(self.zone).replace(tzinfo=None)
                == value
            )
            value = max((early, late), key=lambda point: point.astimezone(UTC))
        mode = "utc" if value.tzinfo is not None else "wall"
        if mode == "wall" and not self.wall:
            raise ValueError(
                "Naive timestamps require source_timezone or naive_wall_clock=True"
            )
        if self.mode not in (None, mode):
            raise ValueError(
                "A process cannot mix aware and unresolved naive timestamps"
            )
        self.mode = mode
        if mode == "utc":
            local = value.astimezone(self.zone) if self.zone else value
            value = value.astimezone(UTC)
        return value, valid, local

    def read(
        self, attributes: Attributes, key: str | None
    ) -> tuple[datetime | None, bool]:
        value = _value(attributes, key)
        if value is None:
            return None, False
        normalized, valid, _ = self.normalize(value)
        return normalized, valid


def _defaults(
    attributes: dict[str, Attribute],
    scope: str,
    globals_: Mapping[str, Attributes],
    policy: ImportPolicy,
) -> dict[str, Attribute]:
    for mapped_scope, key in policy.use_global_defaults:
        if mapped_scope != scope or key in attributes:
            continue
        declaration = globals_.get(scope, {}).get(key)
        if declaration:
            attributes[key] = Attribute(
                scope,
                key,
                declaration.xes_type,
                declaration.value,
                False,
                declaration.raw,
                declaration.children,
            )
    return attributes


def _parse_case(
    element, process, classifier, policy, globals_, clock
) -> tuple[Case, bool]:
    attributes = _defaults(_attributes(element, "trace"), "trace", globals_, policy)
    key = _value(attributes, "concept:name")
    if not isinstance(key, str) or not key:
        raise ValueError("Each trace requires a nonempty concept:name")
    events = []
    availability_assumed = False
    for ordinal, element_event in enumerate(
        child for child in element if _tag(child) == "event"
    ):
        raw = _defaults(_attributes(element_event, "event"), "event", globals_, policy)
        try:
            values = tuple(_value(raw, part) for part in classifier)
            if not isinstance(values[0], str) or not values[0]:
                raise ValueError("Missing activity")
            # An absent secondary classifier value is structurally distinct from a string.
            activity = values
            stamp = _value(raw, "time:timestamp")
            if not isinstance(stamp, (datetime, str)):
                raise TypeError("Missing or invalid event timestamp")
            event_time, valid, local = clock.normalize(stamp)
            available, arrival_valid = clock.read(raw, policy.availability_key)
            availability_assumed |= available is None
            event_id = next(
                (
                    str(_value(raw, field))
                    for field in policy.event_id_keys
                    if _value(raw, field) is not None
                ),
                (process, key, ordinal),
            )
            sequence = _value(raw, policy.sequence_key)
            sequence = sequence if type(sequence) is int else None
            events.append(
                Event(
                    process,
                    key,
                    ordinal,
                    activity,
                    event_time,
                    available or event_time,
                    raw,
                    event_id,
                    valid and (available is None or arrival_valid),
                    local,
                    sequence,
                )
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{process}/{key}, event ordinal {ordinal}: {error}"
            ) from error
    if policy.sequence_key:
        events.sort(key=lambda event: (event.time, event.ordinal))
        ordered = []
        for _, group in groupby(events, key=lambda event: event.time):
            tied = list(group)
            if all(event.source_sequence is not None for event in tied):
                ordered.extend(sorted(tied, key=lambda event: event.order))
            else:
                ordered.extend(replace(event, source_sequence=None) for event in tied)
        events = ordered
    else:
        events.sort(key=lambda event: event.order)

    known_from = {}
    for attribute_key, time_key in policy.trace_known_keys.items():
        known_time, valid = clock.read(attributes, time_key)
        if valid:
            known_from[attribute_key] = known_time
    start, start_valid = clock.read(attributes, policy.start_key)
    start_known, known_valid = clock.read(attributes, policy.start_known_key)
    if not start_valid or (policy.start_known_key and not known_valid):
        start = None

    closure = None
    end, end_valid = clock.read(attributes, policy.closure_key)
    closed_flag = _value(attributes, policy.closure_flag_key)
    flag = closed_flag is True or (
        isinstance(closed_flag, str) and closed_flag.casefold() in {"true", "1"}
    )
    if end is not None and (flag or policy.closure_flag_key is None):
        visible, visible_valid = clock.read(attributes, policy.closure_available_key)
        if policy.closure_available_key is None or visible is not None:
            if events and end < events[-1].time:
                raise ValueError(f"{process}/{key}: closure precedes the final event")
            closure = Closure(
                end,
                max(end, visible or end),
                False,
                end_valid and (visible is None or visible_valid),
            )
    elif flag and policy.closure_available_key:
        visible, visible_valid = clock.read(attributes, policy.closure_available_key)
        if visible is not None and visible_valid:
            if events and visible < events[-1].time:
                raise ValueError(
                    f"{process}/{key}: closure visibility precedes the final event"
                )
            closure = Closure(visible, visible, False, False)
    selected = policy.complete_traces
    if (
        closure is None
        and (selected is True or (selected and key in selected))
        and events
    ):
        last = events[-1]
        closure = Closure(
            last.time, max(last.time, last.available_at), True, last.time_valid
        )
    return Case(
        process,
        key,
        tuple(events),
        attributes,
        known_from,
        start,
        (start_known or start) if start else None,
        closure,
    ), availability_assumed


def load_xes(path: str | Path, policy: ImportPolicy | None = None) -> Log:
    """Load a single XES process, keeping original XML ordinals and attributes."""
    path = Path(path)
    policy = policy or ImportPolicy()
    dataset = path.name.removesuffix(".gz").removesuffix(".xes")
    process = policy.process_key or dataset
    classifier = policy.classifier or (
        ("concept:name", "lifecycle:transition")
        if dataset in LIFECYCLE_LOGS
        else ("concept:name",)
    )
    clock = _Clock(policy)
    globals_: dict[str, Attributes] = {}
    cases = {}
    assumed = False
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        parser = ET.iterparse(stream, events=("start", "end"))
        _, root = next(parser)
        depth = 1
        for action, element in parser:
            if action == "start":
                depth += 1
                continue
            if depth == 2:
                tag = _tag(element)
                if tag == "global":
                    scope = element.get("scope", "")
                    globals_[scope] = _attributes(element, scope)
                if tag == "trace":
                    case, used_fallback = _parse_case(
                        element, process, classifier, policy, globals_, clock
                    )
                    if case.key in cases:
                        raise ValueError(
                            f"{process}: duplicate trace concept:name {case.key!r}"
                        )
                    cases[case.key] = case
                    assumed |= used_fallback
                if tag in {"global", "trace"}:
                    root.remove(element)
                    element.clear()
            depth -= 1
        metadata = _attributes(root, "log")
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    configuration = tuple(
        (item.name, _configuration(getattr(policy, item.name)))
        for item in fields(policy)
    )
    digest.update(repr((process, classifier, configuration)).encode())
    return Log(
        process,
        cases,
        str(path),
        classifier,
        clock.mode or ("wall" if policy.naive_wall_clock else "utc"),
        policy.source_timezone,
        globals_,
        metadata,
        assumed,
        digest.hexdigest(),
    )


def _configuration(value):
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(value))
    if isinstance(value, Mapping):
        return tuple(sorted(value.items()))
    return value


def parse_cutoff(log: Log, value: str | datetime) -> datetime:
    """Resolve a caller-supplied time on the same axis as its process."""
    clock = _Clock(
        ImportPolicy(
            source_timezone=log.source_timezone,
            naive_wall_clock=not log.absolute_time,
        )
    )
    clock.mode = log.clock
    stamp, valid, _ = clock.normalize(value)
    if not valid:
        raise ValueError("An ambiguous cutoff requires an explicit UTC offset")
    return stamp
