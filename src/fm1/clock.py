"""Resolve a supplied timezone without guessing ambiguous event times."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo


def localize(value: datetime, zone: ZoneInfo) -> tuple[datetime, bool]:
    early = value.replace(tzinfo=zone, fold=0)
    late = value.replace(tzinfo=zone, fold=1)
    valid = early.utcoffset() == late.utcoffset() and (
        early.astimezone(UTC).astimezone(zone).replace(tzinfo=None) == value
    )
    return early, valid
