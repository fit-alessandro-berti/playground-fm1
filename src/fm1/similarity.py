"""Case and variant similarity, k-medoids, and name-invariant process profiles."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import RobustScaler, normalize

from .business import Gower
from .forecast import Interval, interval
from .index import PrefixIndex
from .prefix import Encoder, Prefix, case_anchors, ngram_key, seconds
from .records import Activity, Case, Log, Query


@dataclass(frozen=True, slots=True)
class SimilarPrefix:
    case_key: str
    event_count: int
    distance: float
    coverage: float


def similar_prefixes(
    index: PrefixIndex,
    query: Query,
    *,
    limit: int = 16,
    timing: bool = True,
    business: bool = False,
) -> tuple[SimilarPrefix, ...]:
    if query.case.process_key != index.log.process_key:
        raise ValueError("Query and history must belong to the same process")
    if limit < 1:
        raise ValueError("Limit must be positive")
    snapshot = index.snapshot(query.cutoff, exclude=query.case.key)
    prefix = index.encoder.encode(query)
    matches = snapshot.nearest(prefix, timing=timing, business=business, limit=limit)
    return tuple(
        SimilarPrefix(
            snapshot.rows[match.index].ref.case.key,
            snapshot.rows[match.index].prefix.count,
            match.distance.value,
            match.distance.coverage,
        )
        for match in matches
    )


def _completed(log: Log, cutoff: datetime | None) -> list[Case]:
    if cutoff is not None and (cutoff.tzinfo is not None) != log.absolute_time:
        raise ValueError("Cutoff must use the process clock")
    return [
        case
        for case in log.cases.values()
        if case.closure
        and (
            cutoff is None
            or case.context_available_at < cutoff
            or (case.context_available_at == cutoff and not case.closure.assumed)
        )
    ]


def _trace_seconds(case: Case) -> float | None:
    if not case.events or case.closure is None:
        return None
    first, last = case.events[0], case.events[-1]
    return seconds(first.time, last.time, first.time_valid and last.time_valid)


@dataclass(frozen=True, slots=True)
class Variant:
    sequence: tuple[Activity, ...]
    cases: tuple[str, ...]
    duration: Interval | None
    median_gaps: tuple[float | None, ...]


def variants(log: Log, cutoff: datetime | None = None) -> tuple[Variant, ...]:
    groups = defaultdict(list)
    for case in _completed(log, cutoff):
        groups[tuple(event.activity for event in case.events)].append(case)
    result = []
    for sequence, cases in groups.items():
        durations = [
            duration for case in cases if (duration := _trace_seconds(case)) is not None
        ]
        gaps = []
        for i in range(1, len(sequence)):
            delays = [
                delay
                for case in cases
                if (
                    delay := seconds(
                        case.events[i - 1].time,
                        case.events[i].time,
                        case.events[i - 1].time_valid and case.events[i].time_valid,
                    )
                )
                is not None
            ]
            gaps.append(float(np.median(delays)) if delays else None)
        result.append(
            Variant(
                sequence,
                tuple(case.key for case in cases),
                interval(durations, [1.0] * len(durations)),
                tuple(gaps),
            )
        )
    return tuple(
        sorted(
            result, key=lambda variant: (-len(variant.cases), repr(variant.sequence))
        )
    )


@dataclass(frozen=True, slots=True)
class Clustering:
    keys: tuple[object, ...]
    labels: tuple[int, ...]
    medoids: tuple[object, ...]
    objective: float


def k_medoids(
    distances: np.ndarray, clusters: int, *, iterations: int = 100
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic alternate minimization with distance-based initialization."""
    size = len(distances)
    if distances.shape != (size, size) or not 1 <= clusters <= size or iterations < 1:
        raise ValueError(
            "Need a square distance matrix, valid cluster count and iterations"
        )
    medoids = [int(np.argmin(distances.sum(axis=1)))]
    nearest = distances[:, medoids[0]].copy()
    while len(medoids) < clusters:
        nearest[medoids] = -1
        candidate = int(np.argmax(nearest))
        medoids.append(candidate)
        nearest = np.minimum(nearest, distances[:, candidate])
    medoids = np.asarray(medoids)
    for _ in range(iterations):
        labels = np.argmin(distances[:, medoids], axis=1)
        labels[medoids] = np.arange(clusters)
        updated = []
        for cluster in range(clusters):
            members = np.flatnonzero(labels == cluster)
            costs = np.zeros(len(members))
            for offset in range(0, len(members), 256):
                batch = members[offset : offset + 256]
                costs[offset : offset + len(batch)] = distances[
                    np.ix_(batch, members)
                ].sum(axis=1)
            best = int(np.argmin(costs))
            current = np.searchsorted(members, medoids[cluster])
            updated.append(
                medoids[cluster] if costs[current] == costs[best] else members[best]
            )
        if np.array_equal(updated, medoids):
            break
        medoids = np.asarray(updated)
    labels = np.argmin(distances[:, medoids], axis=1)
    labels[medoids] = np.arange(clusters)
    return medoids, labels


def _cluster(
    keys: Sequence,
    rows: list[Prefix],
    durations: list[float | None],
    clusters: int,
    encoder: Encoder,
    *,
    timing: bool,
    business: bool,
) -> Clustering:
    grams = DictVectorizer().fit_transform(
        row.ngrams or {ngram_key(): 1} for row in rows
    )
    distance = pairwise_distances(normalize(grams), metric="cosine")
    np.clip(distance, 0, 1, out=distance)
    progress = np.array([[row.progress, math.log1p(row.repeats)] for row in rows])
    progress = np.clip(RobustScaler().fit_transform(progress), -3, 3)
    distance *= 0.8
    distance += 0.2 * pairwise_distances(progress, metric="manhattan") / 12
    if timing:
        times = np.array(
            [
                [
                    math.log1p(value) if value is not None else np.nan
                    for value in (duration, row.median_gap)
                ]
                for row, duration in zip(rows, durations)
            ]
        )
        for column in times.T:
            available = np.flatnonzero(np.isfinite(column))
            if len(available):
                values = np.clip(
                    RobustScaler().fit_transform(column[available, None]), -3, 3
                )
                for offset in range(0, len(available), 256):
                    indexes = available[offset : offset + 256]
                    key = np.ix_(indexes, available)
                    differences = (
                        np.abs(values[offset : offset + len(indexes)] - values.T) / 6
                    )
                    distance[key] = 0.85 * distance[key] + 0.15 * differences
    if business:
        gower = Gower.fit(encoder.fields, [row.business for row in rows])
        for i, row in enumerate(rows):
            for j in range(i):
                value, coverage = gower.compare(row.business, rows[j].business)
                if value is not None:
                    weight = 0.2 * coverage
                    distance[i, j] = distance[j, i] = (1 - weight) * distance[
                        i, j
                    ] + weight * value
    np.fill_diagonal(distance, 0.0)
    medoids, labels = k_medoids(distance, clusters)
    return Clustering(
        tuple(keys),
        tuple(int(label) for label in labels),
        tuple(keys[medoid] for medoid in medoids),
        float(distance[np.arange(len(rows)), medoids[labels]].sum()),
    )


def cluster_cases(
    log: Log,
    clusters: int,
    *,
    cutoff: datetime | None = None,
    encoder: Encoder | None = None,
    timing: bool = True,
    business: bool = False,
) -> Clustering:
    encoder = encoder or Encoder()
    cases = _completed(log, cutoff)
    if not cases:
        raise ValueError("No eligible completed cases")
    return _cluster(
        [case.key for case in cases],
        [case_anchors(case, encoder)[-1].prefix for case in cases],
        [_trace_seconds(case) for case in cases],
        clusters,
        encoder,
        timing=timing,
        business=business,
    )


def cluster_variants(
    log: Log,
    clusters: int,
    *,
    cutoff: datetime | None = None,
    encoder: Encoder | None = None,
    timing: bool = True,
    business: bool = False,
) -> Clustering:
    encoder = encoder or Encoder()
    groups = variants(log, cutoff)
    if not groups:
        raise ValueError("No eligible completed variants")
    representatives = []
    for group in groups:
        candidates = [log.cases[key] for key in group.cases]
        if group.duration:
            candidates.sort(
                key=lambda case: (
                    abs(duration - group.duration.median)
                    if (duration := _trace_seconds(case)) is not None
                    else math.inf
                )
            )
        representatives.append(candidates[0])
    return _cluster(
        [group.sequence for group in groups],
        [case_anchors(case, encoder)[-1].prefix for case in representatives],
        [group.duration.median if group.duration else None for group in groups],
        clusters,
        encoder,
        timing=timing,
        business=business,
    )


Taxonomy = Mapping[tuple[str, Activity], str]


@dataclass(frozen=True, slots=True)
class ProcessProfile:
    process_key: str
    cases: int
    structure: Mapping[str, float]
    timing: tuple[float, ...] | None
    semantic: Mapping[str, float]
    taxonomy_coverage: float


def process_profile(
    log: Log,
    *,
    cutoff: datetime | None = None,
    taxonomy: Taxonomy | None = None,
) -> ProcessProfile:
    cases = _completed(log, cutoff)
    shapes = Counter()
    semantics = Counter()
    branches = defaultdict(set)
    repeats = observations = 0
    lengths = []
    durations = []
    for case in cases:
        tokens = [event.activity for event in case.events]
        codes = {}
        pattern = tuple(codes.setdefault(token, len(codes)) for token in tokens)
        shapes["pattern:" + ",".join(map(str, pattern))] += 1
        repeats += len(tokens) - len(codes)
        observations += len(tokens)
        lengths.append(len(tokens))
        for a, b in pairwise(tokens):
            branches[a].add(b)
        if taxonomy:
            for token in tokens:
                mapped = taxonomy.get((log.process_key, token))
                if mapped is not None:
                    semantics[mapped] += 1
        if log.absolute_time and (duration := _trace_seconds(case)) is not None:
            durations.append(duration)
    structural = {
        "repeat_rate": repeats / max(observations, 1),
        "branch_rate": sum(len(targets) > 1 for targets in branches.values())
        / max(len(branches), 1),
        "log_median_length": math.log1p(float(np.median(lengths))) if lengths else 0,
    }
    structural.update({key: count / len(cases) for key, count in shapes.items()})
    timing = (
        tuple(np.log1p(np.percentile(durations, [5, 25, 50, 75, 95])).tolist())
        if durations
        else None
    )
    mapped = sum(semantics.values())
    return ProcessProfile(
        log.process_key,
        len(cases),
        structural,
        timing,
        {key: count / mapped for key, count in semantics.items()},
        mapped / max(observations, 1),
    )


def process_distances(profiles: Sequence[ProcessProfile]) -> np.ndarray:
    if not profiles:
        return np.empty((0, 0))
    structure = DictVectorizer().fit_transform(
        profile.structure for profile in profiles
    )
    distance = pairwise_distances(structure, metric="cosine")
    if any(profile.semantic for profile in profiles):
        semantic = DictVectorizer().fit_transform(
            profile.semantic for profile in profiles
        )
        semantic_distances = pairwise_distances(semantic, metric="cosine")
    else:
        semantic_distances = None
    for i, a in enumerate(profiles):
        for j in range(i):
            b = profiles[j]
            numerator, weight = distance[i, j], 1.0
            if a.timing is not None and b.timing is not None:
                numerator += 0.25 * min(
                    1.0, float(np.mean(np.abs(np.subtract(a.timing, b.timing)))) / 2
                )
                weight += 0.25
            if semantic_distances is not None and a.semantic and b.semantic:
                confidence = 0.2 * min(a.taxonomy_coverage, b.taxonomy_coverage)
                numerator += confidence * semantic_distances[i, j]
                weight += confidence
            distance[i, j] = distance[j, i] = numerator / weight
    np.fill_diagonal(distance, 0.0)
    return distance
