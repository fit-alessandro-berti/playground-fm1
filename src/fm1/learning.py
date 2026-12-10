"""Episodic fitting of transferable features with classic statistical models."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .context import FEATURE_NAMES
from .model import Model
from .samples import PrefixSamples, Samples


class Episodes(PrefixSamples):
    def fit(
        self,
        *,
        regularization: float = 0.03,
        on_iteration: Callable[[np.ndarray], None] | None = None,
    ) -> tuple[Model, dict[str, int | float | None]]:
        return fit_samples(
            self.freeze(), regularization=regularization, on_iteration=on_iteration
        )


def grouped_log_loss(
    scores: np.ndarray,
    sizes: np.ndarray,
    starts: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Return conditional log loss and per-candidate normalized probabilities."""
    shifts = np.maximum.reduceat(scores, starts)
    probabilities = np.exp(scores - np.repeat(shifts, sizes))
    totals = np.add.reduceat(probabilities, starts)
    loss = np.mean(np.log(totals) + shifts - scores[targets])
    probabilities /= np.repeat(totals, sizes)
    return float(loss), probabilities


def fit_samples(
    samples: Samples,
    *,
    regularization: float = 0.03,
    on_iteration: Callable[[np.ndarray], None] | None = None,
    warm_start: Model | None = None,
) -> tuple[Model, dict[str, int | float | None]]:
    if not samples.prefixes:
        raise ValueError("No training prefixes. Supply logs with multiple cases")
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("Regularization must be finite and positive")
    starts, targets = samples.groups()
    scaler = StandardScaler()
    features = scaler.fit_transform(samples.activity)

    def loss_and_gradient(weights):
        scores = features @ weights + samples.offsets
        loss, probabilities = grouped_log_loss(scores, samples.sizes, starts, targets)
        probabilities[targets] -= 1
        gradient = features.T @ probabilities / samples.prefixes
        return (
            loss + regularization * (weights @ weights) / 2,
            gradient + regularization * weights,
        )

    zeros = np.zeros(len(FEATURE_NAMES))
    initial = warm_start.activity_weights * scaler.scale_ if warm_start else zeros
    with threadpool_limits(limits=1, user_api="blas"):
        empirical_loss, _ = grouped_log_loss(
            samples.offsets, samples.sizes, starts, targets
        )
        result = minimize(
            loss_and_gradient,
            initial,
            jac=True,
            method="L-BFGS-B",
            callback=on_iteration,
            options={"maxiter": 100, "ftol": 1e-9},
        )
        if not np.isfinite(result.fun) or result.fun > empirical_loss + 1e-8:
            raise RuntimeError("Activity probability optimization failed")
        wait_weights = zeros.copy()
        wait_intercept = 0.0
        if samples.waits.size:
            wait_scaler = StandardScaler()
            standardized = wait_scaler.fit_transform(samples.timing)
            ridge = Ridge(alpha=max(1.0, samples.waits.size * regularization))
            ridge.fit(standardized, samples.waits - samples.wait_priors)
            wait_weights = ridge.coef_ / wait_scaler.scale_
            wait_intercept = float(ridge.intercept_ - wait_scaler.mean_ @ wait_weights)
        model = Model(result.x / scaler.scale_, wait_weights, wait_intercept)
        fitted_wait_error = None
        empirical_wait_error = None
        if samples.waits.size:
            fitted_waits = model.log_waits(samples.timing, samples.wait_priors)
            empirical_waits = np.clip(samples.wait_priors, 0, 40)
            fitted_wait_error = float(np.mean(np.abs(fitted_waits - samples.waits)))
            empirical_wait_error = float(
                np.mean(np.abs(empirical_waits - samples.waits))
            )
    return model, {
        "prefixes": samples.prefixes,
        "candidate_rows": len(samples.activity),
        "timed_prefixes": samples.waits.size,
        "activity_fit_iterations": int(result.nit),
        "activity_fit_converged": bool(result.success),
        "empirical_log_loss": empirical_loss,
        "fitted_log_loss": float(
            result.fun - regularization * (result.x @ result.x) / 2
        ),
        "fitted_log_wait_mae": fitted_wait_error,
        "empirical_log_wait_mae": empirical_wait_error,
    }
