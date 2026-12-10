"""Compile supplied cases into local evidence and vocabulary-free features."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from statistics import median

import numpy as np

from .cases import Case, Special

# Entries are tried from the most specific table to the global table.
CANDIDATE_QUOTAS = (8, 8, 6, 6, 5, 6)
MAX_CANDIDATES = 32
FEATURE_NAMES = (
    "log_prior",
    "start",
    "end",
    "unknown",
    "seen_in_prefix",
    "same_as_last",
    "prefix_frequency",
    "recency",
    "log_prefix_length",
    "prefix_repeat_ratio",
    "log_support_cases",
    "log_global_count",
    "log_position_count",
    "log_suffix_1_count",
    "log_suffix_2_count",
    "log_suffix_3_count",
    "log_exact_count",
    "global_share",
    "position_share",
    "suffix_1_share",
    "suffix_2_share",
    "suffix_3_share",
    "exact_share",
    "log_suffix_support",
    "log_exact_support",
    "last_log_gap",
    "last_gap_known",
    "wait_prior",
    "log_timed_support",
    "end_progress",
    "end_repeat_ratio",
    "repetition_progress",
    "suffix_share_agreement",
    "relative_end_progress",
    "end_length_hazard",
    "candidate_occurrence_overflow",
    "shape_outcome_share",
    "log_shape_outcome_support",
    "shape_wait",
    "gap_alignment",
)


@dataclass(slots=True)
class Stats:
    count: int = 0
    timed: int = 0
    wait_sum: float = 0.0

    def add(self, wait: float | None) -> None:
        self.count += 1
        if wait is not None:
            self.timed += 1
            self.wait_sum += wait

    def remainder(self, included: Iterable[Stats]) -> Stats:
        result = Stats(self.count, self.timed, self.wait_sum)
        for stats in included:
            result.count -= stats.count
            result.timed -= stats.timed
            result.wait_sum -= stats.wait_sum
        return result


EMPTY_STATS = Stats()


@dataclass
class Table:
    outcomes: dict[Hashable, Stats] = field(default_factory=dict)
    total: Stats = field(default_factory=Stats)

    def add(self, label: Hashable, wait: float | None) -> None:
        self.outcomes.setdefault(label, Stats()).add(wait)
        self.total.add(wait)

    @cached_property
    def top(self) -> tuple[Hashable, ...]:
        return tuple(
            sorted(self.outcomes, key=lambda label: -self.outcomes[label].count)
        )


@dataclass(slots=True)
class Node:
    table: Table = field(default_factory=Table)
    children: dict[Hashable, Node] = field(default_factory=dict)


@dataclass(slots=True)
class Cursor:
    """Incremental state of a single query prefix."""

    node: Node | None
    size: int = 0
    suffix: tuple[Hashable, ...] = ()
    frequencies: dict[Hashable, int] = field(default_factory=dict)
    last_position: dict[Hashable, int] = field(default_factory=dict)
    last_gap: float | None = None

    def push(self, activity: Hashable, gap: float | None = None) -> None:
        self.size += 1
        self.suffix = (*self.suffix[-2:], activity)
        self.frequencies[activity] = self.frequencies.get(activity, 0) + 1
        self.last_position[activity] = self.size
        self.last_gap = gap
        if self.node is not None:
            self.node = self.node.children.get(activity)

    def shape(self) -> tuple[int, ...]:
        seen: dict[Hashable, int] = {}
        return (
            self.size.bit_length(),
            *(seen.setdefault(label, len(seen)) for label in self.suffix),
        )

    def relation(self, label: Hashable) -> int:
        if label is Special.END:
            return -1
        position = self.last_position.get(label, 0)
        return min(self.size - position + 1, 4) if position else 0


@dataclass(frozen=True, slots=True)
class Candidates:
    labels: tuple[Hashable, ...]
    features: np.ndarray
    prior: np.ndarray
    wait_prior: np.ndarray


class Context:
    """Build once from the completed examples supplied for a prediction task."""

    def __init__(self, cases: Iterable[Case]):
        cases = tuple(cases)
        if not cases:
            raise ValueError("Supply at least one completed context case")
        self.case_count = len(cases)
        self._lengths = sorted(len(case.activities) for case in cases)
        self._length_location = math.log1p(median(self._lengths))
        gaps = [
            gap
            for case in cases
            for i in range(1, len(case.activities))
            if (gap := case.wait(i)) is not None
        ]
        positive = [gap for gap in gaps if gap > 0]
        self.scale = median(positive) if positive else 1.0
        self.has_timing = bool(gaps)
        self._root = Node()
        self._global = Table()
        self._positions: dict[int, Table] = {}
        self._suffixes: dict[tuple[Hashable, ...], Table] = {}
        self._shapes: dict[tuple[int, ...], Table] = {}
        self._max_occurrences: dict[Hashable, int] = {}
        for case in cases:
            self._add_case(case)

    def _add_case(self, case: Case) -> None:
        for label, count in Counter(case.activities).items():
            self._max_occurrences[label] = max(
                count, self._max_occurrences.get(label, 0)
            )
        cursor = self.cursor()
        for i, label in enumerate((*case.activities, Special.END)):
            wait = case.wait(i)
            # END has deterministic timing and is excluded from relative wait priors.
            transformed = self.log_gap(wait) if label is not Special.END else None
            self._global.add(label, transformed)
            self._positions.setdefault(i.bit_length(), Table()).add(label, transformed)
            self._shapes.setdefault(cursor.shape(), Table()).add(
                cursor.relation(label), transformed
            )
            for width in range(1, len(cursor.suffix) + 1):
                suffix = cursor.suffix[-width:]
                self._suffixes.setdefault(suffix, Table()).add(label, transformed)
            cursor.node.table.add(label, transformed)
            if label is not Special.END:
                cursor.node.children.setdefault(label, Node())
                cursor.push(label, wait)

    def log_gap(self, gap: float | None) -> float | None:
        return math.log1p(min(gap / self.scale, 1e17)) if gap is not None else None

    def cursor(self, prefix: Case | None = None) -> Cursor:
        cursor = Cursor(self._root)
        if prefix is not None:
            for i, activity in enumerate(prefix.activities):
                cursor.push(activity, prefix.wait(i))
        return cursor

    def _tables(self, cursor: Cursor) -> tuple[Table | None, ...]:
        suffixes = tuple(
            self._suffixes.get(cursor.suffix[-width:])
            if len(cursor.suffix) >= width
            else None
            for width in range(1, 4)
        )
        return (
            self._global,
            self._positions.get(cursor.size.bit_length()),
            *suffixes,
            cursor.node.table if cursor.node else None,
        )

    @staticmethod
    def _labels(
        tables: Sequence[Table | None], suffix: tuple[Hashable, ...]
    ) -> tuple[Hashable, ...]:
        labels = dict.fromkeys((Special.END, *reversed(suffix)))
        for table, quota in zip(reversed(tables), CANDIDATE_QUOTAS):
            if table is not None:
                for label in table.top[:quota]:
                    if len(labels) >= MAX_CANDIDATES - 1:
                        break
                    labels[label] = None
        return (*labels, Special.UNKNOWN)

    def candidates(self, cursor: Cursor) -> Candidates:
        tables = self._tables(cursor)
        labels = self._labels(tables, cursor.suffix)
        totals = tuple(
            table.total if table is not None else EMPTY_STATS for table in tables
        )
        # Each level assigns its entire leftover mass to the unnamed outcome.
        columns = []
        for table, total in zip(tables, totals):
            known = [
                table.outcomes.get(label, EMPTY_STATS) if table else EMPTY_STATS
                for label in labels[:-1]
            ]
            columns.append((*known, total.remainder(known)))
        prior = []
        wait_prior = []
        features = []
        log_length = math.log1p(cursor.size)
        repetition = 1 - len(cursor.frequencies) / max(cursor.size, 1)
        if cursor.size == 0:
            repetition = 0.0
        last_gap = self.log_gap(cursor.last_gap)
        overall_wait = totals[0].wait_sum / max(totals[0].timed, 1)
        shape = self._shapes.get(cursor.shape())
        shape_total = shape.total.count if shape else 0
        relations = [cursor.relation(label) for label in labels]
        alternatives = Counter(relations)
        at_risk = bisect_left(self._lengths, cursor.size)
        ended = bisect_right(self._lengths, cursor.size) - at_risk
        length_hazard = (
            ended / (self.case_count - at_risk) if at_risk < self.case_count else 1.0
        )
        for label, stats, relation in zip(labels, zip(*columns), relations):
            shares = [
                item.count / total.count if total.count else 0.0
                for item, total in zip(stats, totals)
            ]
            probability = (stats[0].count + 0.15) / (
                totals[0].count + 0.15 * len(labels)
            )
            wait = overall_wait
            for level, (item, total, share) in enumerate(zip(stats, totals, shares)):
                if level and total.count:
                    strength = total.count / (total.count + 8)
                    probability += strength * (share - probability)
                if item.timed:
                    wait = (item.wait_sum + 5 * wait) / (item.timed + 5)
            frequency = cursor.frequencies.get(label, 0)
            last_position = cursor.last_position.get(label, 0)
            shape_evidence = (
                shape.outcomes.get(relation, EMPTY_STATS) if shape else EMPTY_STATS
            )
            max_occurrences = self._max_occurrences.get(label)
            overflow = max(0, frequency + 1 - max_occurrences) if max_occurrences else 0
            features.append(
                (
                    math.log(probability),
                    float(cursor.size == 0),
                    float(label is Special.END),
                    float(label is Special.UNKNOWN),
                    float(frequency > 0),
                    float(bool(cursor.suffix) and label == cursor.suffix[-1]),
                    frequency / max(cursor.size, 1),
                    1 / (1 + cursor.size - last_position) if last_position else 0.0,
                    log_length,
                    repetition,
                    math.log1p(self.case_count),
                    *(math.log1p(item.count) for item in stats),
                    *shares,
                    math.log1p(max(total.count for total in totals[2:5])),
                    math.log1p(totals[-1].count),
                    last_gap or 0.0,
                    float(last_gap is not None),
                    wait,
                    math.log1p(max(item.timed for item in stats)),
                    log_length if label is Special.END else 0.0,
                    repetition if label is Special.END else 0.0,
                    repetition if frequency else 0.0,
                    shares[2] * shares[3],
                    log_length - self._length_location if label is Special.END else 0.0,
                    length_hazard if label is Special.END else 0.0,
                    math.log1p(overflow),
                    shape_evidence.count / (shape_total * alternatives[relation])
                    if shape_total
                    else 0.0,
                    math.log1p(shape_evidence.count),
                    (shape_evidence.wait_sum + 5 * wait) / (shape_evidence.timed + 5),
                    abs(last_gap - wait) if last_gap is not None else 0.0,
                )
            )
            prior.append(probability)
            wait_prior.append(wait)
        return Candidates(
            labels, np.asarray(features), np.asarray(prior), np.asarray(wait_prior)
        )
