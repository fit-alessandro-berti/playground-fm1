"""Disjoint support and query cases for training and held-out evaluation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from .cases import Case
from .xes import EventLog


@dataclass(frozen=True, slots=True)
class Episode:
    support: tuple[Case, ...]
    queries: tuple[Case, ...]

    def __post_init__(self):
        if not self.support or not self.queries:
            raise ValueError(
                "Prediction requires a nonempty support set and query cases"
            )
        support_ids = {id(case) for case in self.support}
        support_keys = {case.key for case in self.support if case.key}
        if any(
            id(case) in support_ids or case.key in support_keys for case in self.queries
        ):
            raise ValueError("Support and query cases must be disjoint")


def partition(
    log: EventLog, history_fraction: float
) -> tuple[tuple[Case, ...], tuple[Case, ...]]:
    if not 0 < history_fraction < 1:
        raise ValueError("History fraction must be between zero and one")
    cases = log.cases
    if log.clock in {"wall", "utc"} and all(
        case.times and case.times[0] is not None for case in cases
    ):
        cases = tuple(sorted(cases, key=lambda case: case.times[0]))
    # Leave an evaluation case when possible while keeping enough small-log
    # training cases to form an episode.
    count = min(max(2, int(len(cases) * history_fraction)), max(0, len(cases) - 1))
    return cases[:count], cases[count:]


def prefix_positions(size: int, maximum: int | None = None) -> tuple[int, ...]:
    """Select evenly spaced points, including START and END if space permits."""
    if maximum is None or size + 1 <= maximum:
        return tuple(range(size + 1))
    if maximum < 1:
        raise ValueError("The number of prefixes must be positive")
    if maximum == 1:
        return (size // 2,)
    return tuple(i * size // (maximum - 1) for i in range(maximum))


def _pick(
    cases: Sequence[Case], limit: int, rng: np.random.Generator
) -> tuple[Case, ...]:
    if limit < 0:
        raise ValueError("Case limits must be nonnegative")
    if limit == 0 or len(cases) <= limit:
        return tuple(cases)
    return tuple(cases[i] for i in sorted(rng.choice(len(cases), limit, replace=False)))


def training_episodes(
    pool: Sequence[Case],
    *,
    repeats: int,
    support_size: int,
    query_size: int,
    rng: np.random.Generator,
) -> Iterator[Episode]:
    if repeats < 1 or support_size < 1 or query_size < 1:
        raise ValueError("Episode count and case limits must be positive")
    if len(pool) < 2:
        return
    for _ in range(repeats):
        order = rng.permutation(len(pool))
        support_limit = min(support_size, max(1, len(pool) // 2))
        # Vary the amount of evidence across episodes using the same recipe for every log.
        support_count = int(rng.integers(max(1, support_limit // 2), support_limit + 1))
        support = tuple(pool[i] for i in sorted(order[:support_count]))
        queries = tuple(
            pool[i] for i in sorted(order[support_count : support_count + query_size])
        )
        yield Episode(support, queries)


def test_episode(
    log: EventLog,
    *,
    history_fraction: float,
    support_size: int,
    query_size: int,
    seed: int,
    support_keys: Sequence[str] = (),
    query_keys: Sequence[str] = (),
) -> Episode:
    known = {case.key: case for case in log.cases}
    for keys in (support_keys, query_keys):
        if len(set(keys)) != len(keys):
            raise ValueError("Explicit case keys must be unique")
        if unknown := set(keys) - known.keys():
            raise ValueError(f"Unknown case keys: {', '.join(sorted(unknown))}")
    query_ids = set(query_keys)
    if set(support_keys) & query_ids:
        raise ValueError("Support and query cases must be disjoint")
    rng = np.random.default_rng(seed)
    available_support, available_queries = partition(log, history_fraction)
    support = (
        tuple(known[key] for key in support_keys)
        if support_keys
        else _pick(
            [case for case in available_support if case.key not in query_ids],
            support_size,
            rng,
        )
    )
    support_ids = {case.key for case in support}
    queries = (
        tuple(known[key] for key in query_keys)
        if query_keys
        else _pick(
            [case for case in available_queries if case.key not in support_ids],
            query_size,
            rng,
        )
    )
    return Episode(support, queries)
