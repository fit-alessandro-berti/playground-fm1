"""Masked distances for exact prefix reranking."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .business import Gower
from .prefix import Prefix
from .records import Token


def edit_distance(a: tuple[Token, ...], b: tuple[Token, ...]) -> float:
    if a == b:
        return 0.0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (x != y)))
        row = next_row
    return row[-1] / max(len(a), len(b), 1)


@dataclass(frozen=True, slots=True)
class Distance:
    value: float
    coverage: float


def _timing(a: Prefix, b: Prefix, scale: float) -> tuple[float | None, float]:
    pairs = list(zip(a.gaps, b.gaps))
    if a.age_anchor == b.age_anchor:
        pairs.append((a.age, b.age))
    elif a.age is not None:
        pairs.append((a.age, None))
    compared = [
        abs(math.log1p(x / scale) - math.log1p(y / scale))
        for x, y in pairs
        if x is not None and y is not None
    ]
    numerator = min(1.0, sum(compared) / (2 * len(compared))) if compared else 0.0
    comparable_groups = int(bool(compared))
    shared = len(compared)
    available = sum(x is not None or y is not None for x, y in pairs)
    if a.calendar is not None or b.calendar is not None:
        available += 1
        if a.calendar is not None and b.calendar is not None:
            numerator += math.dist(a.calendar, b.calendar) / 2
            shared += 1
            comparable_groups += 1
    return (
        numerator / comparable_groups if comparable_groups else None,
        shared / available if available else 0.0,
    )


def prefix_distance(
    a: Prefix,
    b: Prefix,
    scale: float,
    *,
    timing: bool = True,
    business: Gower | None = None,
) -> Distance:
    if a.process_key != b.process_key:
        raise ValueError("Activity-identity distances require the same process")
    if (a.count == 0) != (b.count == 0):
        raise ValueError("START prefixes use a separate pool")
    denominator = 0.55
    numerator = denominator * edit_distance(a.sequence, b.sequence)
    covered = denominator
    expected = denominator
    if timing:
        value, coverage = _timing(a, b, scale)
        if any(a.gap_mask) or a.age is not None or a.calendar is not None:
            expected += 0.25
        if value is not None:
            numerator += 0.25 * value
            denominator += 0.25
            covered += 0.25 * coverage
    if business is not None and business.specs:
        value, coverage = business.compare(a.business, b.business)
        if any(
            a.business.get(spec.name) and a.business[spec.name].observed
            for spec in business.specs
        ):
            expected += 0.20
        if value is not None:
            numerator += 0.20 * value
            denominator += 0.20
            covered += 0.20 * coverage
    return Distance(numerator / denominator, min(1.0, covered / expected))
