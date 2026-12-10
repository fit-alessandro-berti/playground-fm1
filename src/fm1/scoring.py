"""Score next steps and whole-case continuations for a supplied episode."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from time import perf_counter

from .cases import Case, Special
from .context import Context
from .episodes import Episode, prefix_positions
from .model import Model


def edit_similarity(actual: tuple, predicted: tuple) -> float:
    if actual == predicted:
        return 1.0
    row = list(range(len(predicted) + 1))
    for i, left in enumerate(actual, 1):
        next_row = [i]
        for j, right in enumerate(predicted, 1):
            next_row.append(
                min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (left != right))
            )
        row = next_row
    return 1 - row[-1] / max(len(actual), len(predicted))


def evaluate(
    model: Model,
    episode: Episode,
    *,
    max_prefixes: int | None = None,
    prefix_events: int = 0,
    max_events: int = 64,
    show_cases: bool = False,
    on_case_done: Callable[[], None] | None = None,
) -> dict:
    if prefix_events < 0 or max_events < 1:
        raise ValueError(
            "Prefix length must be nonnegative and event cap must be positive"
        )
    support_start = perf_counter()
    context = Context(episode.support)
    support_seconds = perf_counter() - support_start
    prefixes = hits = covered = wait_count = 0
    empirical_hits = unknown_predictions = 0
    loss = empirical_loss = wait_error = empirical_wait_error = forecast_seconds = 0.0
    exact = 0
    similarity = completion_seconds = 0.0
    stops = Counter()
    details = []
    for case in episode.queries:
        cursor = context.cursor()
        positions = set(prefix_positions(len(case.activities), max_prefixes))
        for i, activity in enumerate((*case.activities, Special.END)):
            wait = case.wait(i)
            if i in positions:
                begin = perf_counter()
                candidates = context.candidates(cursor)
                probabilities = model.probabilities(candidates)
                waits = model.waits(context, cursor, candidates)
                forecast_seconds += perf_counter() - begin
                best = int(probabilities.argmax())
                empirical_best = int(candidates.prior.argmax())
                hits += candidates.labels[best] == activity
                empirical_hits += candidates.labels[empirical_best] == activity
                unknown_predictions += candidates.labels[best] is Special.UNKNOWN
                try:
                    target = candidates.labels.index(activity)
                except ValueError:
                    target = len(candidates.labels) - 1
                else:
                    covered += 1
                loss -= math.log(max(float(probabilities[target]), 1e-15))
                empirical_loss -= math.log(max(float(candidates.prior[target]), 1e-15))
                if (
                    activity is not Special.END
                    and wait is not None
                    and waits[target] is not None
                ):
                    wait_count += 1
                    wait_error += abs(wait - waits[target])
                    base_wait = (
                        math.expm1(candidates.wait_prior[target]) * context.scale
                    )
                    empirical_wait_error += abs(wait - base_wait)
                prefixes += 1
            if activity is not Special.END:
                cursor.push(activity, wait)
        visible = min(prefix_events, len(case.activities))
        prefix = Case(case.activities[:visible], case.times[:visible])
        begin = perf_counter()
        completion = model.complete(context, prefix, max_events=max_events)
        completion_seconds += perf_counter() - begin
        actual = case.activities[visible:]
        stops[completion.status] += 1
        exact += completion.status == "end" and actual == completion.activities
        similarity += edit_similarity(actual, completion.activities)
        if show_cases:
            details.append(
                {
                    "case": case.key,
                    "visible": prefix.activities,
                    "actual_suffix": actual,
                    "predicted_suffix": completion.activities,
                    "waits_seconds": completion.waits,
                    "stop": completion.status,
                }
            )
        if on_case_done is not None:
            on_case_done()
    count = len(episode.queries)
    return {
        "support_cases": len(episode.support),
        "query_cases": count,
        "next_event": {
            "prefixes": prefixes,
            "accuracy": hits / prefixes,
            "empirical_accuracy": empirical_hits / prefixes,
            "log_loss": loss / prefixes,
            "empirical_log_loss": empirical_loss / prefixes,
            "candidate_coverage": covered / prefixes,
            "unnamed_predictions": unknown_predictions,
            "timed_prefixes": wait_count,
            "wait_mae_seconds": wait_error / wait_count if wait_count else None,
            "empirical_wait_mae_seconds": empirical_wait_error / wait_count
            if wait_count
            else None,
        },
        "completion": {
            "initial_visible_events": prefix_events,
            "exact_accuracy": exact / count,
            "mean_edit_similarity": similarity / count,
            "stops": dict(stops),
        },
        "latency": {
            "context_ms": 1000 * support_seconds,
            "mean_forecast_ms": 1000 * forecast_seconds / prefixes,
            "mean_completion_ms": 1000 * completion_seconds / count,
        },
        **({"cases": details} if show_cases else {}),
    }
