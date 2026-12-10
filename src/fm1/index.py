"""Point-in-time context and Scikit-Learn sparse candidate retrieval."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from hashlib import sha256
from itertools import pairwise

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from .business import Gower
from .distance import Distance, prefix_distance
from .prefix import Anchor, Encoder, Prefix, case_anchors, seconds
from .records import Log, Token

Selector = Callable[[Prefix], bool]


@dataclass(frozen=True, slots=True)
class Match:
    index: int
    distance: Distance


class Snapshot:
    def __init__(
        self,
        rows: Sequence[Anchor],
        scale: float,
        encoder: Encoder,
        version: str,
        case_count: int,
        condition: Selector | None = None,
    ):
        self.rows = tuple(rows)
        self.scale = scale
        self.encoder = encoder
        self.version = version
        self.case_count = case_count
        self.condition = condition
        self.starts: list[int] = []
        self.observed: list[int] = []
        self.exact: dict[bytes, list[int]] = defaultdict(list)
        self.suffix: dict[tuple[Token, ...], list[int]] = defaultdict(list)
        for index, row in enumerate(self.rows):
            if row.prefix.count == 0:
                self.starts.append(index)
                continue
            self.observed.append(index)
            self.exact[row.prefix.sequence_hash].append(index)
            for suffix in row.prefix.suffixes:
                self.suffix[suffix].append(index)

    @cached_property
    def _sparse(self) -> tuple[DictVectorizer, NearestNeighbors] | None:
        if not self.observed:
            return None
        vectorizer = DictVectorizer()
        matrix = normalize(
            vectorizer.fit_transform(self.rows[i].prefix.ngrams for i in self.observed)
        )
        neighbors = NearestNeighbors(metric="cosine", algorithm="brute").fit(matrix)
        return vectorizer, neighbors

    @cached_property
    def gower(self) -> Gower:
        return Gower.fit(
            self.encoder.fields, [row.prefix.business for row in self.rows]
        )

    @cached_property
    def clock_only(self) -> Snapshot:
        rows = [
            row
            for row in self.rows
            if (
                row.prefix.count == 0
                or row.ref.event is None
                or row.ref.event.time != row.prefix.anchor
            )
        ]
        if len(rows) == len(self.rows):
            return self
        return Snapshot(
            rows,
            self.scale,
            self.encoder,
            sha256((self.version + ":clock").encode()).hexdigest(),
            len({row.ref.case.key for row in rows}),
            self.condition,
        )

    def nearest(
        self,
        query: Prefix,
        *,
        timing: bool = True,
        business: bool = False,
        limit: int = 64,
        shortlist: int = 256,
    ) -> list[Match]:
        if not limit or not self.rows:
            return []
        pool: set[int] = set()
        if query.count == 0:
            pool.update(self._shortlist(self.starts, query, shortlist))
        else:
            pool.update(
                self._shortlist(
                    self.exact.get(query.sequence_hash, ()), query, shortlist
                )
            )
            for suffix in query.suffixes:
                pool.update(
                    self._shortlist(self.suffix.get(suffix, ()), query, shortlist)
                )
            if self._sparse:
                vectorizer, neighbors = self._sparse
                vector = vectorizer.transform([query.ngrams])
                if vector.nnz:
                    indexes = neighbors.kneighbors(
                        vector,
                        n_neighbors=min(shortlist, len(self.observed)),
                        return_distance=False,
                    )[0]
                    pool.update(self.observed[index] for index in indexes)
            if not pool:
                pool.update(self._shortlist(self.observed, query, shortlist))
        distances = [
            Match(
                index,
                prefix_distance(
                    query,
                    self.rows[index].prefix,
                    self.scale,
                    timing=timing,
                    business=self.gower if business else None,
                ),
            )
            for index in pool
        ]
        distances.sort(
            key=lambda match: (
                match.distance.value,
                -match.distance.coverage,
                abs(self.rows[match.index].prefix.progress - query.progress),
                match.index,
            )
        )
        selected = []
        per_case: dict[str, int] = defaultdict(int)
        for match in distances:
            key = self.rows[match.index].ref.case.key
            if per_case[key] >= 3:
                continue
            selected.append(match)
            per_case[key] += 1
            if len(selected) == limit:
                break
        return selected

    def _shortlist(
        self, indexes: Collection[int], query: Prefix, limit: int
    ) -> list[int]:
        if len(indexes) <= limit:
            return list(indexes)
        # Match progress before applying the more expensive masked distances.
        # Dispersion across the bucket avoids tying every shortlist to the oldest cases.
        ranked = sorted(
            indexes,
            key=lambda index: (
                abs(self.rows[index].prefix.progress - query.progress),
                abs(self.rows[index].prefix.repeats - query.repeats),
            ),
        )
        chosen = []
        counts: dict[str, int] = defaultdict(int)
        for index in ranked:
            key = self.rows[index].ref.case.key
            if counts[key] < 3:
                chosen.append(index)
                counts[key] += 1
            if len(chosen) == limit:
                break
        return chosen


class PrefixIndex:
    """A versioned history with visibility evaluated before search or fitting."""

    def __init__(
        self,
        log: Log,
        encoder: Encoder | None = None,
        *,
        history_cases: Collection[str] | None = None,
    ):
        self.log = log
        self.encoder = encoder or Encoder()
        if history_cases is not None and set(history_cases) - log.cases.keys():
            raise ValueError("Unknown history case keys")
        self.history_cases = frozenset(
            log.cases if history_cases is None else history_cases
        )
        chosen = (case for key, case in log.cases.items() if key in self.history_cases)
        entries = [
            (ready, case.closure.assumed, case.key, case)
            for case in chosen
            if case.closure is not None
            if (ready := case.context_available_at) is not None
        ]
        entries.sort(key=lambda entry: entry[:3])
        self._cases = [case for _, _, _, case in entries]
        self._eligibility = [(ready, assumed) for ready, assumed, _, _ in entries]
        self._positions = {
            case.key: position for position, case in enumerate(self._cases)
        }
        self._version = sha256(
            repr(
                (
                    log.version,
                    tuple(self._positions),
                    self.encoder.fields,
                    self.encoder.calendar,
                )
            ).encode()
        ).hexdigest()
        self._anchors: list[tuple[Anchor, ...]] = []
        self._positive_gaps: list[tuple[float, ...]] = []
        self._cache: OrderedDict[tuple[int, str | None], Snapshot] = OrderedDict()

    def snapshot(
        self,
        cutoff: datetime,
        *,
        exclude: str | None = None,
        condition: Selector | None = None,
    ) -> Snapshot:
        if (cutoff.tzinfo is not None) != self.log.absolute_time:
            raise ValueError("Cutoff must use the process clock")
        # At equality only verified closures are eligible. Synthetic trace
        # ends must precede the cutoff strictly.
        stop = bisect_right(self._eligibility, (cutoff, False))
        if self._positions.get(exclude, stop) >= stop:
            exclude = None
        cache_key = stop, exclude
        if condition is None and cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]
        for case in self._cases[len(self._anchors) : stop]:
            self._anchors.append(case_anchors(case, self.encoder))
            self._positive_gaps.append(
                tuple(
                    gap
                    for left, right in pairwise(case.events)
                    if (
                        gap := seconds(
                            left.time, right.time, left.time_valid and right.time_valid
                        )
                    )
                    is not None
                    and gap > 0
                )
            )
        rows = []
        gaps = []
        count = 0
        for position, case in enumerate(self._cases[:stop]):
            if case.key == exclude:
                continue
            anchors = self._anchors[position]
            if condition is not None:
                anchors = tuple(
                    anchor for anchor in anchors if condition(anchor.prefix)
                )
            if anchors:
                count += 1
                rows.extend(anchors)
                gaps.extend(self._positive_gaps[position])
        scale = max(1.0, float(np.median(gaps))) if gaps else 1.0
        digest = sha256(repr((self._version, stop, exclude)).encode())
        if condition is not None:
            for row in rows:
                digest.update(repr((row.ref.case.key, row.ref.next_index)).encode())
        snapshot = Snapshot(
            rows, scale, self.encoder, digest.hexdigest(), count, condition
        )
        if condition is None:
            self._cache[cache_key] = snapshot
            if len(self._cache) > 2:
                self._cache.popitem(last=False)
        return snapshot
