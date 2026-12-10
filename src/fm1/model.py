"""A reusable linear model for dynamic next-activity and wait prediction."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Hashable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .cases import Case, Special
from .context import FEATURE_NAMES, FEATURE_NAMES_V3, Candidates, Context, Cursor

FORMAT_VERSION = 4


@dataclass(frozen=True, slots=True)
class Outcome:
    activity: Hashable
    probability: float
    wait_seconds: float | None


@dataclass(frozen=True, slots=True)
class Completion:
    activities: tuple[Hashable, ...]
    waits: tuple[float | None, ...]
    status: str


@dataclass(frozen=True, slots=True)
class Model:
    activity_weights: np.ndarray
    wait_weights: np.ndarray
    wait_intercept: float = 0.0

    @classmethod
    def empirical(cls) -> Model:
        """The context backoff model before any learned corrections."""
        return cls(np.zeros(len(FEATURE_NAMES)), np.zeros(len(FEATURE_NAMES)))

    def __post_init__(self):
        for weights in (self.activity_weights, self.wait_weights):
            if weights.shape != (len(FEATURE_NAMES),) or not np.isfinite(weights).all():
                raise ValueError("Invalid model coefficients")
        if not math.isfinite(self.wait_intercept):
            raise ValueError("Invalid wait intercept")

    def activity_scores(self, features: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        return features @ self.activity_weights + offsets

    def log_waits(self, features: np.ndarray, priors: np.ndarray) -> np.ndarray:
        return np.clip(
            priors + features @ self.wait_weights + self.wait_intercept, 0, 40
        )

    def probabilities(
        self,
        candidates: Candidates,
        *,
        allowed: Collection[Hashable] | None = None,
    ) -> np.ndarray:
        scores = self.activity_scores(candidates.features, np.log(candidates.prior))
        if allowed is not None:
            scores = np.where(
                [label in allowed for label in candidates.labels], scores, -np.inf
            )
        weights = np.exp(scores - scores.max())
        return weights / weights.sum()

    def waits(
        self, context: Context, cursor: Cursor, candidates: Candidates
    ) -> list[float | None]:
        if not cursor.size:
            return [None] * len(candidates.labels)
        # Relative waits are learned on a log scale and restored with the supplied cases' scale.
        delays = (
            np.expm1(self.log_waits(candidates.features, candidates.wait_prior))
            * context.scale
            if context.has_timing
            else None
        )
        return [
            0.0
            if label is Special.END
            else (
                float(delays[i])
                if delays is not None and np.isfinite(delays[i])
                else None
            )
            for i, label in enumerate(candidates.labels)
        ]

    def _forecast(self, context: Context, cursor: Cursor) -> tuple[Outcome, ...]:
        candidates = context.candidates(cursor)
        probabilities = self.probabilities(candidates)
        waits = self.waits(context, cursor, candidates)
        order = np.argsort(-probabilities, kind="stable")
        return tuple(
            Outcome(candidates.labels[i], float(probabilities[i]), waits[i])
            for i in order
        )

    def predict(
        self, context: Context, prefix: Case | None = None
    ) -> tuple[Outcome, ...]:
        return self._forecast(context, context.cursor(prefix))

    def complete(
        self,
        context: Context,
        prefix: Case | None = None,
        *,
        max_events: int = 64,
        seed: int | None = None,
    ) -> Completion:
        """Decode a case continuation, using observed branches when available.

        A seed selects reproducible sampling. For a prefix outside the
        support trie, use the learned next-event distribution directly.
        """
        if max_events < 1:
            raise ValueError("The continuation event cap must be positive")
        cursor = context.cursor(prefix)
        activities = []
        waits = []
        rng = np.random.default_rng(seed) if seed is not None else None
        for _ in range(max_events + 1):
            candidates = context.candidates(cursor)
            allowed = cursor.node.table.outcomes if cursor.node is not None else None
            probabilities = self.probabilities(candidates, allowed=allowed)
            selected = (
                int(rng.choice(len(probabilities), p=probabilities))
                if rng is not None
                else int(np.argmax(probabilities))
            )
            activity = candidates.labels[selected]
            if activity is Special.END or activity is Special.UNKNOWN:
                return Completion(tuple(activities), tuple(waits), activity.value)
            if len(activities) == max_events:
                break
            wait = self.waits(context, cursor, candidates)[selected]
            activities.append(activity)
            waits.append(wait)
            cursor.push(activity, wait)
        return Completion(tuple(activities), tuple(waits), "event_cap")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        payload = {
            "format": FORMAT_VERSION,
            "features": FEATURE_NAMES,
            "activity_weights": self.activity_weights.tolist(),
            "wait_weights": self.wait_weights.tolist(),
            "wait_intercept": self.wait_intercept,
        }
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(payload, stream, indent=2, allow_nan=False)
                stream.write("\n")
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> Model:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        schema = tuple(payload.get("features", ()))
        version = payload.get("format")
        legacy = version == 3 and schema == FEATURE_NAMES_V3
        if not (legacy or (version == FORMAT_VERSION and schema == FEATURE_NAMES)):
            raise ValueError(
                "Model format or feature schema changed. Run train.py again"
            )
        weights = (
            np.asarray(payload["activity_weights"], dtype=float),
            np.asarray(payload["wait_weights"], dtype=float),
        )
        if legacy:
            if any(weight.shape != (len(schema),) for weight in weights):
                raise ValueError("Invalid model coefficients")
            padding = len(FEATURE_NAMES) - len(schema)
            weights = tuple(np.pad(weight, (0, padding)) for weight in weights)
        return cls(*weights, float(payload["wait_intercept"]))
