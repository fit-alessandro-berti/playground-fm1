"""Held-out impact, training support, and leave-one-log-out diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

from .context import FEATURE_NAMES, Context
from .episodes import Episode
from .learning import fit_samples, grouped_log_loss
from .model import Model
from .samples import PrefixSamples, Samples
from .scoring import edit_similarity

VARIATION_TOLERANCE = 1e-10
COEFFICIENT_TOLERANCE = 1e-8


@dataclass(frozen=True, slots=True)
class Validation:
    samples: Samples
    context: Context
    actual_cases: tuple[tuple, ...]
    starts: np.ndarray
    targets: np.ndarray

    @classmethod
    def from_episode(cls, episode: Episode, max_prefixes: int) -> Validation:
        context = Context(episode.support)
        collector = PrefixSamples()
        collector.add(context, episode.queries, max_prefixes=max_prefixes)
        samples = collector.freeze()
        starts, targets = samples.groups()
        return cls(
            samples,
            context,
            tuple(case.activities for case in episode.queries),
            starts,
            targets,
        )

    def score(self, model: Model) -> Losses:
        activity = model.activity_scores(self.samples.activity, self.samples.offsets)
        loss, _ = grouped_log_loss(
            activity, self.samples.sizes, self.starts, self.targets
        )
        wait_error = None
        if self.samples.waits.size:
            waits = model.log_waits(self.samples.timing, self.samples.wait_priors)
            wait_error = float(np.mean(np.abs(waits - self.samples.waits)))
        prediction = model.complete(self.context)
        return Losses(
            loss,
            wait_error,
            1
            - mean(
                edit_similarity(actual, prediction.activities)
                for actual in self.actual_cases
            ),
        )


@dataclass(frozen=True, slots=True)
class Losses:
    activity_log_loss: float | None = None
    log_wait_mae: float | None = None
    completion_edit_loss: float | None = None

    def minus(self, other: Losses) -> Losses:
        def difference(first, second):
            return first - second if first is not None and second is not None else None

        return Losses(
            difference(self.activity_log_loss, other.activity_log_loss),
            difference(self.log_wait_mae, other.log_wait_mae),
            difference(self.completion_edit_loss, other.completion_edit_loss),
        )


def _average(scores: Iterable[Losses]) -> Losses:
    scores = tuple(scores)

    def available(attribute):
        values = [
            value
            for score in scores
            if (value := getattr(score, attribute)) is not None
        ]
        return mean(values) if values else None

    return Losses(
        available("activity_log_loss"),
        available("log_wait_mae"),
        available("completion_edit_loss"),
    )


def _evidence(samples: Samples) -> tuple[np.ndarray, np.ndarray]:
    """Count activity choices and timed rows with identifying feature variation."""
    activity = np.zeros(len(FEATURE_NAMES), dtype=int)
    timing = activity.copy()
    if samples.prefixes:
        starts, _ = samples.groups()
        spread = np.maximum.reduceat(samples.activity, starts, axis=0)
        spread -= np.minimum.reduceat(samples.activity, starts, axis=0)
        activity = np.count_nonzero(spread > VARIATION_TOLERANCE, axis=0)
    if samples.waits.size:
        timing = (
            np.ptp(samples.timing, axis=0) > VARIATION_TOLERANCE
        ) * samples.waits.size
    return activity, timing


def _support(
    counts: np.ndarray,
    coefficient: float,
    refits: list[float],
) -> dict[str, int | float | None]:
    examples = int(counts.sum())
    stability = None
    if examples and refits and abs(coefficient) > COEFFICIENT_TOLERANCE:
        stability = mean(
            float(weight * np.sign(coefficient) > COEFFICIENT_TOLERANCE)
            for weight in refits
        )
    return {
        "examples": examples,
        "logs": int(np.count_nonzero(counts)),
        "effective_logs": examples**2 / float(counts @ counts) if examples else 0.0,
        "sign_stability": stability,
    }


def _ablate(model: Model, feature: int, wait_center: float) -> Model:
    activity = model.activity_weights.copy()
    waits = model.wait_weights.copy()
    activity[feature] = 0.0
    intercept = model.wait_intercept + wait_center * waits[feature]
    waits[feature] = 0.0
    return Model(activity, waits, intercept)


def diagnose(
    model: Model,
    batches: Mapping[str, Samples],
    episodes: Mapping[str, Episode],
    *,
    regularization: float,
    max_prefixes: int,
    on_check_done: Callable[[], object] | None = None,
) -> dict:
    validation = {
        name: Validation.from_episode(episode, max_prefixes)
        for name, episode in episodes.items()
    }
    trained = {name: batch for name, batch in batches.items() if batch.prefixes}
    evidence = {name: _evidence(batch) for name, batch in batches.items()}
    wait_total = sum(len(batch.waits) for batch in trained.values())
    wait_center = (
        sum(batch.timing.sum(axis=0) for batch in trained.values()) / wait_total
        if wait_total
        else np.zeros(len(FEATURE_NAMES))
    )
    refits = {}
    contributions = []
    impacts = []
    with threadpool_limits(limits=1, user_api="blas"):
        full = {name: sample.score(model) for name, sample in validation.items()}
        reference = _average(full.values())
        empirical = _average(
            sample.score(Model.empirical()) for sample in validation.values()
        )
        for name, batch in batches.items():
            others = [key for key in validation if key != name]
            effect = Losses()
            fold_converged = None
            if name in trained and len(trained) > 1:
                remaining = Samples.combine(
                    value for key, value in trained.items() if key != name
                )
                reduced, fit = fit_samples(
                    remaining, regularization=regularization, warm_start=model
                )
                fold_converged = fit["activity_fit_converged"]
                if fold_converged:
                    refits[name] = reduced
                effect = _average(
                    validation[key].score(reduced).minus(full[key]) for key in others
                )
            contributions.append(
                {
                    "log": name,
                    "training_prefixes": batch.prefixes,
                    "timed_prefixes": batch.waits.size,
                    "variable_activity_features": int(
                        np.count_nonzero(evidence[name][0])
                    ),
                    "variable_wait_features": int(np.count_nonzero(evidence[name][1])),
                    "other_validation_logs": len(others)
                    if fold_converged is not None
                    else 0,
                    "refit_converged": fold_converged,
                    "benefit": asdict(effect),
                }
            )
            if on_check_done is not None:
                on_check_done()
        for i, name in enumerate(FEATURE_NAMES):
            reduced = _ablate(model, i, float(wait_center[i]))
            impact = _average(
                sample.score(reduced).minus(full[key])
                for key, sample in validation.items()
            )
            training = {}
            for task, coefficients, index in (
                ("activity", "activity_weights", 0),
                ("wait", "wait_weights", 1),
            ):
                counts = {key: values[index][i] for key, values in evidence.items()}
                total = sum(counts.values())
                training[task] = _support(
                    np.asarray(list(counts.values())),
                    getattr(model, coefficients)[i],
                    [
                        getattr(fold, coefficients)[i] if total > counts[key] else 0.0
                        for key, fold in refits.items()
                    ],
                )
            impacts.append(
                {"feature": name, "benefit": asdict(impact), "training": training}
            )
            if on_check_done is not None:
                on_check_done()
    return {
        "validation": {
            "logs": len(validation),
            "cases": sum(len(sample.actual_cases) for sample in validation.values()),
            "prefixes": sum(sample.samples.prefixes for sample in validation.values()),
            "timed_prefixes": sum(
                sample.samples.waits.size for sample in validation.values()
            ),
            "model": asdict(reference),
            "empirical": asdict(empirical),
        },
        "features": impacts,
        "logs": contributions,
    }
