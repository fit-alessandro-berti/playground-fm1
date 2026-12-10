"""Discover stochastic process constraints and align a replayed prefix."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from weakref import WeakKeyDictionary

from ..forecast import Forecaster
from ..index import Snapshot
from ..prefix import Prefix
from ..records import Activity, Marker, Query, Token


@dataclass(frozen=True, slots=True)
class Node:
    operator: str
    children: tuple[Node, ...] = ()
    activity: Activity | None = None


EMPTY = Node("empty")


def _combine(operator: str, children) -> Node:
    if operator == "choice":
        children = tuple(dict.fromkeys(children))
    else:
        children = tuple(child for child in children if child != EMPTY)
    return (
        EMPTY
        if not children
        else children[0]
        if len(children) == 1
        else Node(operator, children)
    )


def discover(sequences) -> Node:
    """Learn shared sequences, exclusive branches and evidenced parallel blocks.

    Fully observed order reversals within equal-activity blocks support an
    interleaving operator. Irreducible blocks keep their recorded variants.
    """
    sequences = tuple(dict.fromkeys(sequences))
    if not sequences or sequences == ((),):
        return EMPTY
    if len(sequences) == 1:
        return _combine(
            "sequence", (Node("activity", activity=label) for label in sequences[0])
        )
    if () in sequences:
        return _combine(
            "choice", (EMPTY, discover(sequence for sequence in sequences if sequence))
        )

    shared = min(map(len, sequences))
    front = 0
    while front < shared and len({sequence[front] for sequence in sequences}) == 1:
        front += 1
    back = 0
    while (
        back < shared - front
        and len({sequence[-1 - back] for sequence in sequences}) == 1
    ):
        back += 1
    if front or back:
        first = sequences[0]
        return _combine(
            "sequence",
            (
                discover((first[:front],)),
                discover(
                    sequence[front : len(sequence) - back] for sequence in sequences
                ),
                discover((first[len(first) - back :],)),
            ),
        )

    labels = set(sequences[0])
    if len(labels) >= 2 and all(
        len(sequence) == len(labels) and set(sequence) == labels
        for sequence in sequences
    ):
        precedence = {
            pair
            for sequence in sequences
            for i, a in enumerate(sequence)
            for pair in ((a, b) for b in sequence[i + 1 :])
        }
        if len(precedence) == len(labels) * (len(labels) - 1):
            return _combine(
                "parallel", (Node("activity", activity=label) for label in sequences[0])
            )

    groups = defaultdict(list)
    for sequence in sequences:
        groups[sequence[0]].append(sequence)
    return _combine("choice", (discover(group) for group in groups.values()))


@lru_cache(maxsize=16384)
def nullable(node: Node) -> bool:
    if node.operator == "activity":
        return False
    if node.operator == "choice":
        return any(nullable(child) for child in node.children)
    return all(nullable(child) for child in node.children)


@lru_cache(maxsize=16384)
def enabled(node: Node) -> frozenset[Activity]:
    if node.operator == "activity":
        return frozenset((node.activity,))
    choices = set()
    for child in node.children:
        choices.update(enabled(child))
        if node.operator == "sequence" and not nullable(child):
            break
    return frozenset(choices)


@lru_cache(maxsize=16384)
def advance(node: Node, activity: Activity) -> Node | None:
    if node.operator == "activity":
        return EMPTY if node.activity == activity else None
    alternatives = []
    for i, child in enumerate(node.children):
        if activity in enabled(child):
            remainder = advance(child, activity)
            if node.operator == "sequence":
                remainder = _combine("sequence", (remainder, *node.children[i + 1 :]))
            if node.operator == "parallel":
                remainder = _combine(
                    "parallel", (*node.children[:i], remainder, *node.children[i + 1 :])
                )
            alternatives.append(remainder)
        if node.operator == "sequence" and not nullable(child):
            break
    return _combine("choice", alternatives) if alternatives else None


class ProcessTreeForecaster(Forecaster):
    """Empirical waits and transition probabilities constrained by enabled work."""

    def __init__(self, index, **options):
        super().__init__(index, estimator="suffix", **options)
        self._trees: WeakKeyDictionary = WeakKeyDictionary()

    def _weights(
        self, prefix: Prefix, snapshot: Snapshot, query: Query
    ) -> dict[int, float]:
        base = super()._weights(prefix, snapshot, query)
        if not base:
            return base
        if snapshot not in self._trees:
            cases = {row.ref.case.key: row.ref.case for row in snapshot.rows}
            self._trees[snapshot] = discover(
                tuple(event.activity for event in case.events)
                for case in cases.values()
            )
        state = self._trees[snapshot]
        for event in query.events:
            state = advance(state, event.activity)
            if state is None:
                # An unaligned case uses the same suffix backoff as the benchmark control.
                return base
        possible: set[Token] = set(enabled(state))
        if nullable(state):
            possible.add(Marker.END)
        constrained = {
            i: weight
            for i, weight in base.items()
            if snapshot.rows[i].activity in possible
        }
        return constrained or base
