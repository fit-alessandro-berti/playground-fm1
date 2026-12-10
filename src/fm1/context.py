"""Compile supplied cases into local evidence and vocabulary-free features."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from heapq import nlargest
from itertools import chain
from statistics import median

import numpy as np

from .cases import Case, Special

# Entries are tried from the most specific table to the global table.
CANDIDATE_QUOTAS = (8, 8, 6, 6, 5, 6)
MAX_CANDIDATES = 32
MAX_TABLE_CANDIDATES = max(CANDIDATE_QUOTAS)
RECENT_GAPS = 4
FEATURE_NAMES_V3 = (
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
FEATURE_NAMES = (
    *FEATURE_NAMES_V3,
    "candidate_case_prevalence",
    "successor_case_prevalence",
    "candidate_position_distance",
    "log_repeat_run_length",
    "novelty_progress",
    "recent_log_gap_mean",
    "recent_log_gap_trend",
    "recent_gap_coverage",
    "recent_wait_alignment",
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
        outcome = self.outcomes.get(label)
        if outcome is None:
            outcome = self.outcomes[label] = Stats()
        outcome.add(wait)
        self.total.add(wait)

    @cached_property
    def top(self) -> tuple[Hashable, ...]:
        return tuple(
            nlargest(
                MAX_TABLE_CANDIDATES,
                self.outcomes,
                key=lambda label: self.outcomes[label].count,
            )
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
    run_length: int = 0
    gaps: deque[float | None] = field(default_factory=lambda: deque(maxlen=RECENT_GAPS))

    def push(self, activity: Hashable, gap: float | None = None) -> None:
        self.run_length = (
            self.run_length + 1 if self.suffix and activity == self.suffix[-1] else 1
        )
        if self.size:
            self.gaps.append(gap)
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
        self._positions: defaultdict[int, Table] = defaultdict(Table)
        self._suffixes: defaultdict[tuple[Hashable, ...], Table] = defaultdict(Table)
        self._shapes: defaultdict[tuple[int, ...], Table] = defaultdict(Table)
        self._max_occurrences: dict[Hashable, int] = {}
        self._candidate_cases: Counter[Hashable] = Counter()
        self._successor_cases: Counter[tuple[Hashable, Hashable]] = Counter()
        self._candidate_positions: defaultdict[Hashable, float] = defaultdict(float)
        for case in cases:
            self._add_case(case)
        for label in self._candidate_positions:
            self._candidate_positions[label] /= self._global.outcomes[label].count

    def _add_case(self, case: Case) -> None:
        for label, count in Counter(case.activities).items():
            self._max_occurrences[label] = max(
                count, self._max_occurrences.get(label, 0)
            )
            self._candidate_cases[label] += 1
        self._candidate_cases[Special.END] += 1
        edges = set()
        cursor = self.cursor()
        for i, label in enumerate(chain(case.activities, (Special.END,))):
            wait = case.wait(i)
            # END has deterministic timing and is excluded from relative wait priors.
            transformed = self.log_gap(wait) if label is not Special.END else None
            self._global.add(label, transformed)
            self._candidate_positions[label] += math.log1p(i)
            self._positions[i.bit_length()].add(label, transformed)
            self._shapes[cursor.shape()].add(cursor.relation(label), transformed)
            if cursor.suffix:
                edges.add((cursor.suffix[-1], label))
            for width in range(1, len(cursor.suffix) + 1):
                suffix = cursor.suffix[-width:]
                self._suffixes[suffix].add(label, transformed)
            cursor.node.table.add(label, transformed)
            if label is not Special.END:
                if label not in cursor.node.children:
                    cursor.node.children[label] = Node()
                cursor.push(label, wait)
        self._successor_cases.update(edges)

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
        counts = tuple(total.count for total in totals)
        strengths = (0.0, *(count / (count + 8) for count in counts[1:]))
        prior_denominator = counts[0] + 0.15 * len(labels)
        log_suffix_support = math.log1p(max(counts[2:5]))
        log_exact_support = math.log1p(counts[-1])

        prior = []
        wait_prior = []
        features = []
        size = cursor.size
        prefix_size = max(size, 1)
        log_length = math.log1p(size)
        relative_progress = log_length - self._length_location
        repetition = 1 - len(cursor.frequencies) / prefix_size if size else 0.0
        log_case_count = math.log1p(self.case_count)
        last_gap = self.log_gap(cursor.last_gap)
        gaps = [self.log_gap(gap) for gap in cursor.gaps if gap is not None]
        recent_gap_mean = sum(gaps) / len(gaps) if gaps else 0.0
        recent_gap_trend = gaps[-1] - gaps[0] if gaps else 0.0
        recent_gap_coverage = len(gaps) / RECENT_GAPS
        previous = cursor.suffix[-1] if cursor.suffix else Special.UNKNOWN
        previous_support = self._candidate_cases[previous]
        repeat_run_length = math.log1p(cursor.run_length)
        overall_wait = totals[0].wait_sum / max(totals[0].timed, 1)
        shape = self._shapes.get(cursor.shape())
        shape_total = shape.total.count if shape else 0
        relations = [cursor.relation(label) for label in labels]
        alternatives = Counter(relations)
        at_risk = bisect_left(self._lengths, size)
        ended = bisect_right(self._lengths, size) - at_risk
        length_hazard = (
            ended / (self.case_count - at_risk) if at_risk < self.case_count else 1.0
        )
        for label, stats, relation in zip(labels, zip(*columns), relations):
            shares = [
                item.count / count if count else 0.0
                for item, count in zip(stats, counts)
            ]
            probability = (stats[0].count + 0.15) / prior_denominator
            wait = overall_wait
            for item, strength, share in zip(stats, strengths, shares):
                if strength:
                    probability += strength * (share - probability)
                if item.timed:
                    wait = (item.wait_sum + 5 * wait) / (item.timed + 5)
            frequency = cursor.frequencies.get(label, 0)
            last_position = cursor.last_position.get(label, 0)
            position = self._candidate_positions.get(label)
            same_as_last = label == previous and bool(cursor.suffix)
            end = label is Special.END
            unknown = label is Special.UNKNOWN
            shape_evidence = (
                shape.outcomes.get(relation, EMPTY_STATS) if shape else EMPTY_STATS
            )
            max_occurrences = self._max_occurrences.get(label)
            overflow = max(0, frequency + 1 - max_occurrences) if max_occurrences else 0
            features.append(
                (
                    math.log(probability),
                    float(size == 0),
                    float(end),
                    float(unknown),
                    float(frequency > 0),
                    float(same_as_last),
                    frequency / prefix_size,
                    1 / (1 + size - last_position) if last_position else 0.0,
                    log_length,
                    repetition,
                    log_case_count,
                    *(math.log1p(item.count) for item in stats),
                    *shares,
                    log_suffix_support,
                    log_exact_support,
                    last_gap or 0.0,
                    float(last_gap is not None),
                    wait,
                    math.log1p(max(item.timed for item in stats)),
                    log_length if end else 0.0,
                    repetition if end else 0.0,
                    repetition if frequency else 0.0,
                    shares[2] * shares[3],
                    relative_progress if end else 0.0,
                    length_hazard if end else 0.0,
                    math.log1p(overflow),
                    shape_evidence.count / (shape_total * alternatives[relation])
                    if shape_total
                    else 0.0,
                    math.log1p(shape_evidence.count),
                    (shape_evidence.wait_sum + 5 * wait) / (shape_evidence.timed + 5),
                    abs(last_gap - wait) if last_gap is not None else 0.0,
                    self._candidate_cases[label] / self.case_count,
                    self._successor_cases[previous, label] / previous_support
                    if previous_support
                    else 0.0,
                    abs(log_length - position) if position is not None else 0.0,
                    repeat_run_length if same_as_last else 0.0,
                    relative_progress
                    if size and frequency == 0 and not (end or unknown)
                    else 0.0,
                    recent_gap_mean,
                    recent_gap_trend,
                    recent_gap_coverage,
                    abs(recent_gap_mean - wait) if gaps else 0.0,
                )
            )
            prior.append(probability)
            wait_prior.append(wait)
        return Candidates(
            labels, np.asarray(features), np.asarray(prior), np.asarray(wait_prior)
        )
