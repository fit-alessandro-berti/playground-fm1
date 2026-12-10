"""Case sequences with optional event times, independent of any log format."""

from __future__ import annotations

import math
from collections.abc import Hashable
from dataclasses import dataclass
from enum import Enum


class Special(Enum):
    END = "end"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class Case:
    activities: tuple[Hashable, ...]
    times: tuple[float | None, ...] = ()
    key: str = ""

    def __post_init__(self):
        if self.times and len(self.times) != len(self.activities):
            raise ValueError("Supply one time per activity, or omit times")
        if any(isinstance(activity, Special) for activity in self.activities):
            raise ValueError("Activity labels cannot be reserved model outcomes")
        if any(time is not None and not math.isfinite(time) for time in self.times):
            raise ValueError("Event times must be finite")

    def wait(self, target: int) -> float | None:
        """Wait from the preceding event to target, or to the recorded end."""
        if target == 0:
            return None
        if target == len(self.activities):
            return 0.0
        if not self.times:
            return None
        previous, current = self.times[target - 1 : target + 1]
        if previous is None or current is None or current < previous:
            return None
        gap = current - previous
        return gap if math.isfinite(gap) else None
