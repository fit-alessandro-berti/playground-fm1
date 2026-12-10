"""Coverage-aware forecast and rollout metrics for shared replay points."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from ..distance import edit_distance
from ..forecast import Forecast
from ..kpi import CostRule, DeadlineRule, actual_kpis, predicted_kpis
from ..prefix import seconds
from ..rollout import Rollout
from .replay import ReplayPoint


@dataclass
class Metrics:
    count: int = 0
    forecast_count: int = 0
    unseen_count: int = 0
    absent_context_count: int = 0
    fallback_count: int = 0
    timing_target_count: int = 0
    correct: int = 0
    supported_correct: int = 0
    losses: list[float] = field(default_factory=list)
    all_losses: list[float] = field(default_factory=list)
    wait_errors: list[float] = field(default_factory=list)
    conditional_wait_errors: list[float] = field(default_factory=list)
    interval_hit: list[bool] = field(default_factory=list)
    interval_width: list[float] = field(default_factory=list)
    instantaneous_support: list[float] = field(default_factory=list)
    effective_support: list[float] = field(default_factory=list)
    context_sizes: list[float] = field(default_factory=list)
    timing_coverage: list[float] = field(default_factory=list)
    tail: list[float] = field(default_factory=list)

    def update(self, observation: ReplayPoint, forecast: Forecast) -> None:
        self.count += 1
        self.instantaneous_support.append(forecast.distinct_cases)
        self.effective_support.append(forecast.effective_cases)
        self.context_sizes.append(forecast.context_cases)
        self.timing_coverage.append(forecast.timing_coverage)
        self.tail.append(forecast.unresolved_tail)
        self.fallback_count += forecast.status == "unconditioned_activity_fallback"
        self.timing_target_count += observation.wait is not None
        probabilities = forecast.probabilities
        target = observation.target
        self.forecast_count += bool(probabilities)
        self.absent_context_count += not forecast.context_labels
        seen = target in forecast.context_labels
        unseen = bool(forecast.context_labels) and not seen
        self.unseen_count += unseen
        predicted = max(probabilities, key=probabilities.get) if probabilities else None
        self.correct += predicted == target
        if seen:
            self.supported_correct += predicted == target
            self.losses.append(-math.log(max(probabilities.get(target, 0), 1e-15)))
        self.all_losses.append(-math.log(max(probabilities.get(target, 0), 1e-15)))
        if observation.wait is None:
            return
        timing = forecast.wait_interval()
        if timing is not None:
            self.wait_errors.append(abs(timing.median - observation.wait))
            self.interval_hit.append(timing.lower <= observation.wait <= timing.upper)
            self.interval_width.append(timing.upper - timing.lower)
        conditional = forecast.wait_interval(target)
        if conditional is not None:
            self.conditional_wait_errors.append(
                abs(conditional.median - observation.wait)
            )

    def result(self) -> dict:
        return {
            "prefixes": self.count,
            "forecast_count": self.forecast_count,
            "activity_forecast_coverage": _ratio(self.forecast_count, self.count),
            "unseen_target_count": self.unseen_count,
            "no_context_label_count": self.absent_context_count,
            "idle_fallback_count": self.fallback_count,
            "accuracy_all": _ratio(self.correct, self.count),
            "accuracy_context_supported": _ratio(
                self.supported_correct, len(self.losses)
            ),
            "log_loss_context_supported": _mean(self.losses),
            "log_loss_all_clipped_at_1e-15": _mean(self.all_losses),
            "wait_targets": self.timing_target_count,
            "wait_forecasts": len(self.wait_errors),
            "wait_forecast_coverage": _ratio(
                len(self.wait_errors), self.timing_target_count
            ),
            "wait_mae_seconds": _mean(self.wait_errors),
            "conditional_wait_forecasts": len(self.conditional_wait_errors),
            "conditional_wait_mae_seconds": _mean(self.conditional_wait_errors),
            "wait_interval_coverage": _mean(self.interval_hit),
            "wait_interval_mean_width_seconds": _mean(self.interval_width),
            "mean_context_cases": _mean(self.context_sizes),
            "mean_distinct_support": _mean(self.instantaneous_support),
            "mean_effective_case_support": _mean(self.effective_support),
            "mean_timed_sample_mass": _mean(self.timing_coverage),
            "mean_unresolved_tail": _mean(self.tail),
        }


def _mean(values) -> float | None:
    return float(np.mean(values)) if len(values) else None


def _ratio(numerator, denominator) -> float | None:
    return numerator / denominator if denominator else None


@dataclass
class RolloutMetrics:
    examples: int = 0
    suffix_similarities: list[float] = field(default_factory=list)
    suffix_exact: list[float] = field(default_factory=list)
    unresolved_shares: list[float] = field(default_factory=list)
    end_recall_mass: list[float] = field(default_factory=list)
    end_prob_brier_lower: list[float] = field(default_factory=list)
    end_prob_brier_upper: list[float] = field(default_factory=list)
    errors: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    interval_coverage: list[bool] = field(default_factory=list)
    interval_width: list[float] = field(default_factory=list)
    sla_lower: list[float] = field(default_factory=list)
    sla_upper: list[float] = field(default_factory=list)
    sla_interval_width: list[float] = field(default_factory=list)

    def update(
        self,
        point: ReplayPoint,
        rollout: Rollout,
        *,
        deadline: DeadlineRule | None,
        cost: CostRule | None,
    ) -> None:
        self.examples += 1
        suffix = point.suffix(rollout.horizon_seconds)
        simulated = [
            tuple(event.activity for event in path.suffix) for path in rollout.paths
        ]
        self.suffix_similarities.append(
            _mean([1 - edit_distance(suffix, path) for path in simulated])
        )
        self.suffix_exact.append(_mean([suffix == path for path in simulated]))
        self.unresolved_shares.append(rollout.unresolved_share)
        horizon = rollout.cutoff + timedelta(seconds=rollout.horizon_seconds)
        closed = point.query.case.closure
        if closed.time_valid:
            end_by_horizon = closed.time <= horizon
            bounds = rollout.deadline_bounds(horizon)
            lower, upper = sorted(
                (float(end_by_horizon) - bound) ** 2 for bound in bounds
            )
            self.end_prob_brier_lower.append(lower)
            self.end_prob_brier_upper.append(upper)
            if end_by_horizon:
                self.end_recall_mass.append(bounds[0])
        else:
            end_by_horizon = False
        reports = predicted_kpis(
            point.query,
            rollout,
            deadline=deadline,
            cost=cost,
            level=rollout.first.level,
        )
        due = deadline.resolve(point.query) if deadline else None
        actual = actual_kpis(point.query.case, deadline=due, cost=cost)
        remaining = seconds(point.query.cutoff, closed.time, closed.time_valid)
        if (
            end_by_horizon
            and remaining is not None
            and reports.remaining_time is not None
        ):
            estimate = reports.remaining_time
            self.errors["remaining_time"].append(abs(estimate.median - remaining))
            self.interval_coverage.append(estimate.lower <= remaining <= estimate.upper)
            self.interval_width.append(estimate.upper - estimate.lower)
        if end_by_horizon:
            for name in (
                "trace_duration",
                "verified_lead_time",
                "rework_count",
                "cost",
            ):
                predicted, observed = getattr(reports, name), getattr(actual, name)
                if predicted is not None and observed is not None:
                    self.errors[name].append(abs(predicted.median - observed))
        if actual.on_time is not None and reports.on_time_bounds:
            lower, upper = sorted(
                (float(actual.on_time) - bound) ** 2 for bound in reports.on_time_bounds
            )
            self.sla_lower.append(lower)
            self.sla_upper.append(upper)
            self.sla_interval_width.append(
                reports.on_time_bounds[1] - reports.on_time_bounds[0]
            )

    def result(self) -> dict:
        return {
            "examples": self.examples,
            "suffix_mean_similarity": _mean(self.suffix_similarities),
            "suffix_exact_accuracy": _mean(self.suffix_exact),
            "mean_unresolved_share": _mean(self.unresolved_shares),
            "mean_end_probability_when_end_within_horizon": _mean(self.end_recall_mass),
            "end_targets_within_horizon": len(self.end_recall_mass),
            "end_brier_lower": _mean(self.end_prob_brier_lower),
            "end_brier_upper": _mean(self.end_prob_brier_upper),
            "kpi_mae": {
                name: _mean(values) for name, values in sorted(self.errors.items())
            },
            "kpi_error_counts": {
                name: len(values) for name, values in sorted(self.errors.items())
            },
            "remaining_time_interval_coverage": _mean(self.interval_coverage),
            "remaining_time_interval_width_seconds": _mean(self.interval_width),
            "sla_examples": len(self.sla_lower),
            **(
                {
                    "sla_brier_lower": _mean(self.sla_lower),
                    "sla_brier_upper": _mean(self.sla_upper),
                    "sla_probability_bound_width": _mean(self.sla_interval_width),
                }
                if self.sla_lower
                else {}
            ),
        }
