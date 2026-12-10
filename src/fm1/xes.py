"""Read activity sequences from XES, with optional timing on a common axis."""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

from .cases import Case
from .clock import localize

WALL_EPOCH = datetime.fromisoformat("1970-01-01")


@dataclass(frozen=True, slots=True)
class EventLog:
    cases: tuple[Case, ...]
    clock: str


def dataset_key(path: str | Path) -> str:
    return Path(path).name.removesuffix(".gz").removesuffix(".xes")


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _attributes(element: ET.Element) -> dict[str, str | None]:
    return {
        child.attrib["key"]: child.get("value")
        for child in element
        if "key" in child.attrib
    }


def _event_time(
    raw: str | None, zone: ZoneInfo | None
) -> tuple[float | None, str | None]:
    if raw is None:
        return None, None
    try:
        stamp = datetime.fromisoformat(raw)
    except ValueError:
        return None, None
    if stamp.tzinfo is None:
        if zone is None:
            return (stamp - WALL_EPOCH).total_seconds(), "wall"
        stamp, valid = localize(stamp, zone)
        if not valid:
            return None, "utc"
    return stamp.timestamp(), "utc"


def _trace(
    element: ET.Element,
    number: int,
    zone: ZoneInfo | None,
) -> tuple[Case, set[str]]:
    key = _attributes(element).get("concept:name") or f"trace-{number}"
    events = []
    clocks = set()
    for event in element:
        if _tag(event) != "event":
            continue
        attributes = _attributes(event)
        activity = attributes.get("concept:name")
        if not activity:
            raise ValueError(f"{key}: each event needs a concept:name")
        time, clock = _event_time(attributes.get("time:timestamp"), zone)
        if clock is not None:
            clocks.add(clock)
        events.append((activity, time))
    if len(clocks) > 1:
        events = [(activity, None) for activity, _ in events]
    elif all(time is not None for _, time in events):
        events.sort(key=lambda event: event[1])
    return Case(
        tuple(activity for activity, _ in events),
        tuple(time for _, time in events),
        key,
    ), clocks


def load_xes(path: str | Path, *, source_timezone: str | None = None) -> EventLog:
    path = Path(path)
    zone = ZoneInfo(source_timezone) if source_timezone else None
    opener = gzip.open if path.suffix == ".gz" else open
    cases = []
    keys = set()
    clocks = set()
    with opener(path, "rb") as stream:
        iterator = ET.iterparse(stream, events=("start", "end"))
        _, root = next(iterator)
        if _tag(root) != "log":
            raise ValueError(f"{path}: expected an XES log")
        for action, element in iterator:
            if action != "end" or _tag(element) != "trace":
                continue
            case, observed = _trace(element, len(cases), zone)
            if case.key in keys:
                raise ValueError(f"{path}: duplicate case key {case.key!r}")
            keys.add(case.key)
            cases.append(case)
            clocks.update(observed)
            root.remove(element)
    clock = "mixed" if len(clocks) > 1 else next(iter(clocks), "untimed")
    return EventLog(tuple(cases), clock)
