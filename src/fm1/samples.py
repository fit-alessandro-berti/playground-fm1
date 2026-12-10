"""Collect reusable, vocabulary-free training and validation rows."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .cases import Case, Special
from .context import FEATURE_NAMES, Context
from .episodes import prefix_positions


@dataclass(frozen=True, slots=True)
class Samples:
    activity: np.ndarray
    offsets: np.ndarray
    sizes: np.ndarray
    choices: np.ndarray
    timing: np.ndarray
    wait_priors: np.ndarray
    waits: np.ndarray

    @property
    def prefixes(self) -> int:
        return len(self.sizes)

    def groups(self) -> tuple[np.ndarray, np.ndarray]:
        starts = np.cumsum(self.sizes) - self.sizes
        return starts, starts + self.choices

    @classmethod
    def combine(cls, batches: Iterable[Samples]) -> Samples:
        batches = tuple(batches)
        if not batches:
            return PrefixSamples().freeze()
        return cls(
            np.concatenate([batch.activity for batch in batches]),
            np.concatenate([batch.offsets for batch in batches]),
            np.concatenate([batch.sizes for batch in batches]),
            np.concatenate([batch.choices for batch in batches]),
            np.concatenate([batch.timing for batch in batches]),
            np.concatenate([batch.wait_priors for batch in batches]),
            np.concatenate([batch.waits for batch in batches]),
        )


@dataclass
class PrefixSamples:
    _features: list[np.ndarray] = field(default_factory=list)
    _offsets: list[np.ndarray] = field(default_factory=list)
    _choices: list[int] = field(default_factory=list)
    _timing: list[np.ndarray] = field(default_factory=list)
    _wait_priors: list[float] = field(default_factory=list)
    _waits: list[float] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self._choices)

    def add(
        self,
        context: Context,
        cases: Iterable[Case],
        *,
        max_prefixes: int | None = None,
    ) -> None:
        for case in cases:
            cursor = context.cursor()
            positions = set(prefix_positions(len(case.activities), max_prefixes))
            for i, activity in enumerate((*case.activities, Special.END)):
                wait = case.wait(i)
                if i in positions:
                    candidates = context.candidates(cursor)
                    try:
                        selected = candidates.labels.index(activity)
                    except ValueError:
                        selected = len(candidates.labels) - 1
                    self._features.append(candidates.features)
                    self._offsets.append(np.log(candidates.prior))
                    self._choices.append(selected)
                    if (
                        wait is not None
                        and activity is not Special.END
                        and context.has_timing
                    ):
                        self._timing.append(candidates.features[selected])
                        self._wait_priors.append(candidates.wait_prior[selected])
                        self._waits.append(context.log_gap(wait))
                if activity is not Special.END:
                    cursor.push(activity, wait)

    def freeze(self) -> Samples:
        width = len(FEATURE_NAMES)
        return Samples(
            np.concatenate(self._features) if self.count else np.empty((0, width)),
            np.concatenate(self._offsets) if self.count else np.empty(0),
            np.asarray([len(matrix) for matrix in self._features], dtype=np.intp),
            np.asarray(self._choices, dtype=np.intp),
            np.asarray(self._timing).reshape(-1, width),
            np.asarray(self._wait_priors),
            np.asarray(self._waits),
        )
