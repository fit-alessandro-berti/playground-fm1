"""Evaluation of known variants, labeled anomalies and policy changes."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from sklearn.metrics import roc_auc_score

from ..anomaly import Anomaly, calibrate, event_score
from ..forecast import Forecast
from ..index import PrefixIndex
from ..kpi import ScenarioComparison
from ..records import Marker, Query
from ..similarity import similar_prefixes
from .metrics import _mean, _ratio
from .replay import ReplayPoint


def variant_search(
    index: PrefixIndex, cases: Collection[str], *, neighbors: int = 5
) -> dict:
    checked = supported = correct = 0
    reciprocal_rank = []
    for key in cases:
        case = index.log.cases[key]
        if case.closure is None or not case.events:
            continue
        last = case.events[-1]
        cutoff = max(last.time, case.context_available_at)
        query = Query.from_case(case, cutoff)
        relevant = tuple(event.activity for event in case.events)
        snapshot = index.snapshot(cutoff, exclude=case.key)
        matching = {
            row.ref.case.key
            for row in snapshot.rows
            if row.prefix.count == len(relevant)
            and row.activity == Marker.END
            and tuple(event.activity for event in row.ref.case.events) == relevant
        }
        checked += 1
        if not matching:
            continue
        supported += 1
        results = similar_prefixes(index, query, limit=neighbors)
        ranks = [
            rank
            for rank, match in enumerate(results, start=1)
            if match.case_key in matching and match.event_count == len(relevant)
        ]
        correct += bool(ranks)
        reciprocal_rank.append(1 / min(ranks) if ranks else 0)
    return {
        "cases": checked,
        "known_variant_queries": supported,
        "known_variant_coverage": _ratio(supported, checked),
        "hit_rate_at_k": _ratio(correct, supported),
        "mean_reciprocal_rank": _mean(reciprocal_rank),
        "neighbors": neighbors,
    }


@dataclass(frozen=True, slots=True)
class ScoredCase:
    key: str
    cutoff: datetime
    scores: tuple[Anomaly, ...]
    deviated_sources: frozenset[str] = frozenset()


def evaluate_anomalies(
    earlier: Sequence[ScoredCase],
    later: Sequence[ScoredCase],
    *,
    alert_rate: float = 0.05,
) -> dict:
    if (
        earlier
        and later
        and (
            max(case.cutoff for case in earlier) >= min(case.cutoff for case in later)
            or {case.key for case in earlier} & {case.key for case in later}
        )
    ):
        raise ValueError("Calibration requires earlier cutoffs and disjoint cases")
    thresholds = calibrate((case.scores for case in earlier), alert_rate=alert_rate)
    result = {}
    for source in ("activity", "timing", "ongoing"):
        values = []
        targets = []
        flagged = []
        totals = {True: 0, False: 0}
        for case in later:
            changed = source in case.deviated_sources
            totals[changed] += 1
            scores = [
                value
                for score in case.scores
                if (value := getattr(score, f"{source}_score")) is not None
            ]
            if not scores:
                continue
            maximum = max(scores)
            values.append(maximum)
            targets.append(changed)
            flagged.append(
                any(source in thresholds.flags(score) for score in case.scores)
            )
        positive = sum(targets)
        negative = len(targets) - positive
        threshold = getattr(thresholds, source)
        # Ranks preserve the ordering of extreme and infinite empirical scores.
        ranks = {value: rank for rank, value in enumerate(sorted(set(values)))}
        result[source] = {
            "threshold": threshold
            if threshold is None or math.isfinite(threshold)
            else "infinity",
            "tested": len(later),
            "scored": len(values),
            "positive_coverage": _ratio(positive, totals[True]),
            "negative_coverage": _ratio(negative, totals[False]),
            "auc": float(roc_auc_score(targets, [ranks[value] for value in values]))
            if positive and negative
            else None,
            "true_positive_rate": _ratio(
                sum(flag and target for flag, target in zip(flagged, targets)), positive
            )
            if threshold is not None
            else None,
            "false_positive_rate": _ratio(
                sum(flag and not target for flag, target in zip(flagged, targets)),
                negative,
            )
            if threshold is not None
            else None,
        }
    return result


@dataclass(frozen=True, slots=True)
class InjectionRecord:
    key: str
    cutoff: datetime
    observed: Anomaly
    activity_change: Anomaly | None
    timing_change: Anomaly | None


def injection_record(point: ReplayPoint, forecast: Forecast) -> InjectionRecord | None:
    if (
        point.mode != "event"
        or point.target == Marker.END
        or point.wait is None
        or (forecast.probabilities.get(point.target, 0) <= 0)
    ):
        return None
    observed = event_score(forecast, point.target, point.wait)
    alternatives = {
        label: weight
        for label, weight in forecast.probabilities.items()
        if label not in {point.target, Marker.END}
    }
    activity_change = (
        event_score(
            forecast,
            min(alternatives, key=alternatives.get),
            point.wait,
        )
        if alternatives
        else None
    )
    waits = [
        sample.wait
        for sample in forecast.samples
        if sample.activity == point.target and sample.wait is not None
    ]
    timing_change = (
        event_score(forecast, point.target, max([point.wait, *waits]) * 2 + 1)
        if waits
        else None
    )
    return InjectionRecord(
        point.query.case.key,
        point.query.cutoff,
        observed,
        activity_change,
        timing_change,
    )


def injected_anomalies(records: Sequence[InjectionRecord]) -> dict:
    """Hold out later cases and score independent activity and wait changes."""
    if not records:
        return evaluate_anomalies((), ())
    cutoff = records[len(records) // 2].cutoff
    early = defaultdict(list)
    clean = defaultdict(list)
    activity_changes = defaultdict(list)
    time_changes = defaultdict(list)
    for record in records:
        key = record.key
        observed = record.cutoff
        score = record.observed
        if observed < cutoff:
            early[key].append((observed, score))
            continue
        clean[key].append((observed, score))
        if record.activity_change is not None:
            activity_changes[key].append((observed, record.activity_change))
        if record.timing_change is not None:
            time_changes[key].append((observed, record.timing_change))

    def cases(groups, deviation=frozenset()):
        return [
            ScoredCase(
                key,
                max(time for time, _ in rows),
                tuple(score for _, score in rows),
                deviation,
            )
            for key, rows in groups.items()
        ]

    earlier = cases({key: value for key, value in early.items() if key not in clean})
    later = cases(clean)
    activity = evaluate_anomalies(
        earlier, [*later, *cases(activity_changes, frozenset({"activity"}))]
    )
    timing = evaluate_anomalies(
        earlier, [*later, *cases(time_changes, frozenset({"timing"}))]
    )
    return {
        "activity": activity["activity"],
        "timing": timing["timing"],
        "ongoing": activity["ongoing"],
        "calibration_cases": len(earlier),
    }


def evaluate_scenarios(
    comparisons: Iterable[tuple[ScenarioComparison, Mapping[str, float]]],
) -> dict:
    """Compare scenario medians and SLA bounds against controlled or documented effects."""
    errors = defaultdict(list)
    totals = defaultdict(int)
    sla_hits = []
    unresolved = []
    for comparison, truth in comparisons:
        unresolved.append(comparison.scenario.unresolved_share)
        for key, value in truth.items():
            totals[key] += 1
            if key == "on_time_probability":
                if comparison.on_time_difference_bounds:
                    lower, upper = comparison.on_time_difference_bounds
                    sla_hits.append(lower <= value <= upper)
            elif key in comparison.median_differences:
                errors[key].append(abs(value - comparison.median_differences[key]))
    return {
        "delta_mae": {
            key: _mean(errors[key]) for key in totals if key != "on_time_probability"
        },
        "delta_coverage": {
            key: _ratio(len(errors[key]), total)
            for key, total in totals.items()
            if key != "on_time_probability"
        },
        "sla_effect_bound_coverage": _mean(sla_hits),
        "sla_effect_scoring_coverage": _ratio(
            len(sla_hits), totals["on_time_probability"]
        ),
        "mean_unresolved_share": _mean(unresolved),
    }
