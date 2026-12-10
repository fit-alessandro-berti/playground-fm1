"""Clock conversions shared by timestamp import and mapped deadlines."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo


def localize(value: datetime, zone: ZoneInfo) -> tuple[datetime, bool]:
    """Resolve local time, preserving an ordering point for unknown offsets."""
    early = value.replace(tzinfo=zone, fold=0)
    late = value.replace(tzinfo=zone, fold=1)
    if early.utcoffset() == late.utcoffset():
        valid = early.astimezone(UTC).astimezone(zone).replace(tzinfo=None) == value
        return early, valid
    return max((early, late), key=lambda point: point.astimezone(UTC)), False


def time_on_axis(
    value: object,
    reference: datetime,
    timezone: str | None = None,
) -> datetime | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None and reference.tzinfo is not None and timezone:
        value, valid = localize(value, ZoneInfo(timezone))
        if not valid:
            return None
    if (value.tzinfo is None) != (reference.tzinfo is None):
        return None
    return value.astimezone(UTC) if value.tzinfo is not None else value
