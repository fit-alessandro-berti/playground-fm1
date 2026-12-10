"""Episodic fitting of transferable features with classic statistical models."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .cases import Case, Special
from .context import FEATURE_NAMES, Context
from .model import Model


def prefix_positions(size: int, maximum: int | None = None) -> tuple[int, ...]:
    """Select evenly spaced points, including START and END if space permits."""
    if maximum is None or size + 1 <= maximum:
        return tuple(range(size + 1))
    if maximum < 1:
        raise ValueError("The number of prefixes must be positive")
    if maximum == 1:
        return (size // 2,)
    return tuple(i * size // (maximum - 1) for i in range(maximum))


@dataclass
class Episodes:
    _features: list[np.ndarray] = field(default_factory=list)
    _offsets: list[np.ndarray] = field(default_factory=list)
    _targets: list[int] = field(default_factory=list)
    _wait_features: list[np.ndarray] = field(default_factory=list)
    _wait_targets: list[float] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self._targets)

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
                    self._targets.append(selected)
                    if (
                        wait is not None
                        and activity is not Special.END
                        and context.has_timing
                    ):
                        self._wait_features.append(candidates.features[selected])
                        self._wait_targets.append(
                            context.log_gap(wait) - candidates.wait_prior[selected]
                        )
                if activity is not Special.END:
                    cursor.push(activity, wait)

    def fit(
        self, *, regularization: float = 0.03
    ) -> tuple[Model, dict[str, int | float]]:
        if not self.count:
            raise ValueError("No training prefixes. Supply logs with multiple cases")
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("Regularization must be finite and positive")
        sizes = np.asarray([len(matrix) for matrix in self._features])
        starts = np.concatenate(([0], sizes.cumsum()[:-1]))
        targets = starts + np.asarray(self._targets)
        offsets = np.concatenate(self._offsets)
        features = np.concatenate(self._features)
        scaler = StandardScaler()
        features = scaler.fit_transform(features)

        def loss_and_gradient(weights):
            scores = features @ weights + offsets
            shifts = np.maximum.reduceat(scores, starts)
            probabilities = np.exp(scores - np.repeat(shifts, sizes))
            totals = np.add.reduceat(probabilities, starts)
            loss = np.mean(np.log(totals) + shifts - scores[targets])
            probabilities /= np.repeat(totals, sizes)
            probabilities[targets] -= 1
            gradient = features.T @ probabilities / self.count
            return (
                loss + regularization * (weights @ weights) / 2,
                gradient + regularization * weights,
            )

        initial = np.zeros(len(FEATURE_NAMES))
        with threadpool_limits(limits=1, user_api="blas"):
            initial_loss, _ = loss_and_gradient(initial)
            result = minimize(
                loss_and_gradient,
                initial,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 100, "ftol": 1e-9},
            )
            if not np.isfinite(result.fun) or result.fun > initial_loss + 1e-8:
                raise RuntimeError("Activity probability optimization failed")
            wait_weights = np.zeros(len(FEATURE_NAMES))
            wait_intercept = 0.0
            if self._wait_targets:
                wait_features = np.asarray(self._wait_features)
                wait_scaler = StandardScaler()
                standardized = wait_scaler.fit_transform(wait_features)
                ridge = Ridge(alpha=max(1.0, len(wait_features) * regularization))
                ridge.fit(standardized, self._wait_targets)
                wait_weights = ridge.coef_ / wait_scaler.scale_
                wait_intercept = float(
                    ridge.intercept_ - wait_scaler.mean_ @ wait_weights
                )
        model = Model(result.x / scaler.scale_, wait_weights, wait_intercept)
        return model, {
            "prefixes": self.count,
            "candidate_rows": int(sizes.sum()),
            "timed_prefixes": len(self._wait_targets),
            "empirical_log_loss": float(initial_loss),
            "fitted_log_loss": float(
                result.fun - regularization * (result.x @ result.x) / 2
            ),
        }
