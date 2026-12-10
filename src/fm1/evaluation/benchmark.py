"""Reproducible, fixed-rule comparisons across complete held-out files."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime

from ..business import FieldSpec, local_fields
from ..forecast import Forecaster
from ..index import PrefixIndex
from ..kpi import CostRule, DeadlineRule
from ..models import CompetingRisksForecaster, ProcessTreeForecaster, TreeForecaster
from ..prefix import Encoder
from ..records import Log, Marker
from ..rollout import RolloutConfig, Simulator
from .diagnostics import injected_anomalies, injection_record, variant_search
from .metrics import Metrics, RolloutMetrics
from .replay import MODES, Mode, case_split, distributed, replay_points

METHODS = (
    "sequence",
    "sequence_timing",
    "sequence_timing_business",
    "first_order",
    "suffix",
    "suffix_replay",
    "process_tree",
    "competing_risks",
    "random_forest",
)
FEATURE_RUNS = frozenset(METHODS[:3])


@dataclass(frozen=True, slots=True)
class BenchmarkOptions:
    history_fraction: float = 0.7
    max_cases: int | None = None
    anchors_per_case: int | None = None
    modes: tuple[Mode, ...] = MODES
    methods: tuple[str, ...] = METHODS
    calendar: bool = False
    interval_level: float = 0.9
    rollout_examples: int = 0
    rollout: RolloutConfig = field(
        default_factory=lambda: RolloutConfig(paths=16, seed=0)
    )
    forest_trees: int = 24

    def __post_init__(self):
        if not self.methods or not set(self.methods) <= set(METHODS):
            raise ValueError("Select known benchmark methods")
        if self.rollout_examples < 0:
            raise ValueError("Rollout example count must be nonnegative")


@dataclass(frozen=True, slots=True)
class ProcessRules:
    fields: tuple[FieldSpec, ...] = ()
    deadline: DeadlineRule | None = None
    cost: CostRule | None = None
    administrative_cutoffs: Mapping[str, datetime] = field(default_factory=dict)


def _models(index: PrefixIndex, rules: ProcessRules, options: BenchmarkOptions):
    for method in dict.fromkeys(options.methods):
        base = {"level": options.interval_level}
        if method == "sequence":
            yield method, Forecaster(index, timing=False, **base)
        elif method in {"sequence_timing", "sequence_timing_business"}:
            yield (
                method,
                Forecaster(index, business=method.endswith("business"), **base),
            )
        elif method in {"first_order", "suffix", "suffix_replay"}:
            yield method, Forecaster(index, estimator=method, **base)
        elif method == "process_tree":
            yield method, ProcessTreeForecaster(index, **base)
        elif method == "competing_risks":
            yield (
                method,
                CompetingRisksForecaster(index, rules.administrative_cutoffs, **base),
            )
        elif method == "random_forest":
            yield (
                method,
                TreeForecaster(
                    index, business=True, trees=options.forest_trees, **base
                ),
            )


def benchmark_log(
    log: Log,
    options: BenchmarkOptions | None = None,
    *,
    rules: ProcessRules | None = None,
) -> dict:
    options = options or BenchmarkOptions()
    rules = rules if rules is not None else ProcessRules(local_fields(log.process_key))
    split = case_split(log, options.history_fraction)
    eligible = tuple(
        split.evaluation[i]
        for i in distributed(len(split.evaluation), options.max_cases)
    )
    points = replay_points(
        log, eligible, anchors_per_case=options.anchors_per_case, modes=options.modes
    )
    rollouts = (
        set(distributed(len(points), options.rollout_examples))
        if options.rollout_examples
        else set()
    )
    index = PrefixIndex(
        log,
        Encoder(rules.fields, calendar=options.calendar),
        history_cases=split.history,
    )
    models = dict(_models(index, rules, options))
    metrics = {name: defaultdict(Metrics) for name in models}
    simulations = {name: RolloutMetrics() for name in models}
    field_presence: Counter[str] = Counter()
    timings = []
    anomaly_records = []
    anomaly_model = (
        "sequence_timing" if "sequence_timing" in models else next(iter(models))
    )
    common_count = 0
    for i, point in enumerate(points):
        query = point.query
        prefix = index.encoder.encode(query)
        observed_fields = {
            name for name, value in prefix.business.items() if value.observed
        }
        field_presence.update(observed_fields)
        snapshot = index.snapshot(query.cutoff, exclude=query.case.key)
        predictions = {
            name: model.predict_prefix(query, prefix, snapshot)
            for name, model in models.items()
        }
        if (record := injection_record(point, predictions[anomaly_model])) is not None:
            anomaly_records.append(record)
        comparable = False
        if observed_fields and "sequence_timing_business" in predictions:
            comparable = any(
                snapshot.gower.compare(prefix.business, sample.anchor.prefix.business)[
                    0
                ]
                is not None
                for sample in predictions["sequence_timing_business"].samples
            )
        common = bool(
            comparable
            and FEATURE_RUNS <= predictions.keys()
            and all(
                predictions[name].probabilities.get(point.target, 0) > 0
                and (
                    point.wait is None or predictions[name].wait_interval() is not None
                )
                for name in FEATURE_RUNS
            )
        )
        common_count += common
        groups = ["all", point.mode, "tied" if point.tied else "untied"]
        if prefix.count <= 3:
            groups.append("short_prefix")
        if snapshot.case_count <= 8:
            groups.append("small_context")
        if point.target == Marker.END:
            groups.append("end_target")
        groups.append(
            "optional_field_observed" if observed_fields else "optional_field_absent"
        )
        if comparable:
            groups.append("optional_field_comparable")
        for name, forecast in predictions.items():
            for group in groups:
                metrics[name][group].update(point, forecast)
            label_status = (
                "no_context_labels"
                if not forecast.context_labels
                else "context_supported_target"
                if point.target in forecast.context_labels
                else "unseen_target"
            )
            metrics[name][label_status].update(point, forecast)
            if common and name in FEATURE_RUNS:
                metrics[name]["business_common_scored"].update(point, forecast)
            if i in rollouts:
                rollout = Simulator(models[name]).run(query, options.rollout)
                simulations[name].update(
                    point, rollout, deadline=rules.deadline, cost=rules.cost
                )
            if name == "competing_risks":
                timings.append(forecast.censoring_cases)
    return {
        "process": log.process_key,
        "source_version": log.version,
        "classifier": log.classifier,
        "clock": log.clock,
        "source_timezone": log.source_timezone,
        "event_time_visibility_assumed": log.availability_assumed,
        "duration_kpi": log.duration_kpi,
        "split": {
            "history_cases": len(split.history),
            "evaluation_cases": len(split.evaluation),
            "sampled_evaluation_cases": len(eligible),
            "forecast_points": len(points),
        },
        "optional_fields": {
            spec.name: {
                "mapping": asdict(spec),
                "observed_count": field_presence[spec.name],
                "presence": field_presence[spec.name] / len(points) if points else None,
            }
            for spec in rules.fields
        },
        "business_common_prefixes": common_count,
        "max_administrative_censor_support": max(timings, default=0),
        "methods": {
            name: {
                "one_step": {
                    group: score.result()
                    for group, score in sorted(metrics[name].items())
                },
                **({"rollout": simulations[name].result()} if rollouts else {}),
            }
            for name in models
        },
        "variant_retrieval": variant_search(index, eligible),
        "injected_anomalies": injected_anomalies(anomaly_records),
    }


def benchmark_transfer(
    development: Sequence[Log],
    held_out: Sequence[Log],
    options: BenchmarkOptions | None = None,
    *,
    rules: Mapping[str, ProcessRules] | None = None,
) -> dict:
    """Evaluate frozen settings on separate development and held-out processes."""
    if not development or not held_out:
        raise ValueError("Supply both development and held-out logs")
    processes = [log.process_key for log in (*development, *held_out)]
    sources = [log.source for log in (*development, *held_out)]
    if len(set(processes)) != len(processes) or len(set(sources)) != len(sources):
        raise ValueError(
            "Each process and source file must belong to exactly one partition"
        )
    options = options or BenchmarkOptions()
    mappings = dict(rules or {})
    return {
        "frozen_options": asdict(options),
        "development": [
            benchmark_log(log, options, rules=mappings.get(log.process_key))
            for log in development
        ],
        "held_out": [
            benchmark_log(log, options, rules=mappings.get(log.process_key))
            for log in held_out
        ],
    }
