"""Command-line entry points for the local XES baseline."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

from .business import FieldSpec, local_fields
from .evaluation import BenchmarkOptions, ProcessRules, benchmark_transfer
from .evaluation.benchmark import METHODS
from .evaluation.replay import MODES
from .forecast import Forecast, Forecaster
from .index import PrefixIndex
from .kpi import CostRule, DeadlineRule, compare_scenario, predicted_kpis
from .models import CompetingRisksForecaster, ProcessTreeForecaster, TreeForecaster
from .prefix import Encoder
from .records import Marker, Query
from .rollout import (
    Rollout,
    RolloutConfig,
    Scenario,
    Simulator,
    observed_value,
    rescale_wait,
)
from .similarity import cluster_cases, cluster_variants, similar_prefixes
from .xes import ImportPolicy, load_xes, parse_cutoff


def _source_options(parser: argparse.ArgumentParser) -> None:
    clocks = parser.add_mutually_exclusive_group()
    clocks.add_argument("--source-timezone", help="IANA timezone for source timestamps")
    clocks.add_argument(
        "--wall-clock",
        action="store_true",
        help="Declare offline naive wall-clock replay",
    )
    parser.add_argument(
        "--complete-traces",
        action="store_true",
        help="Treat imported traces as complete offline",
    )
    parser.add_argument(
        "--config", type=Path, help="JSON file of per-source import and business rules"
    )
    parser.add_argument(
        "--output", type=Path, help="Write the JSON report to this file"
    )


def _rollout_options(parser: argparse.ArgumentParser, *, paths: int) -> None:
    parser.add_argument("--paths", type=int, default=paths)
    parser.add_argument("--max-events", type=int, default=50)
    parser.add_argument("--horizon-hours", type=float, default=24 * 30)
    parser.add_argument("--seed", type=int, default=0)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fm1", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    profile = commands.add_parser(
        "profile", help="Inspect XES event and attribute counts"
    )
    profile.add_argument("logs", nargs="+", type=Path)
    _source_options(profile)

    prediction = commands.add_parser(
        "forecast", help="Forecast a case at a clock or event watermark"
    )
    prediction.add_argument("log", type=Path)
    prediction.add_argument("case")
    prediction.add_argument("--cutoff", help="Timestamp on the process clock")
    anchors = prediction.add_mutually_exclusive_group()
    anchors.add_argument(
        "--ordinal", type=int, help="Zero-based XML ordinal for event replay"
    )
    anchors.add_argument(
        "--start",
        action="store_true",
        help="Forecast at the verified initiation watermark",
    )
    prediction.add_argument(
        "--incomplete-cutoff",
        action="store_true",
        help="Disable idle-time conditioning",
    )
    prediction.add_argument(
        "--estimator",
        choices=(
            "neighbors",
            "first_order",
            "suffix",
            "suffix_replay",
            "process_tree",
            "competing_risks",
            "random_forest",
        ),
        default="neighbors",
    )
    prediction.add_argument("--sequence-only", action="store_true")
    prediction.add_argument("--business", action="store_true")
    prediction.add_argument("--calendar", action="store_true")
    prediction.add_argument("--level", type=float, default=0.9)
    prediction.add_argument("--similar", type=int, default=0, metavar="K")
    prediction.add_argument(
        "--wait-factor", type=float, help="Compare a scenario that scales sampled waits"
    )
    prediction.add_argument(
        "--condition-field", help="Allowlisted observed field name for a scenario"
    )
    prediction.add_argument("--condition-value", help="Observed value as JSON")
    _rollout_options(prediction, paths=0)
    _source_options(prediction)

    benchmark = commands.add_parser(
        "benchmark", help="Compare fixed estimators on held-out XES files"
    )
    benchmark.add_argument("--development", nargs="+", type=Path, required=True)
    benchmark.add_argument("--held-out", nargs="+", type=Path, required=True)
    benchmark.add_argument("--history-fraction", type=float, default=0.7)
    benchmark.add_argument("--max-cases", type=int)
    benchmark.add_argument("--anchors-per-case", type=int)
    benchmark.add_argument("--rollout-examples", type=int, default=3)
    benchmark.add_argument("--forest-trees", type=int, default=24)
    benchmark.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    benchmark.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    benchmark.add_argument("--calendar", action="store_true")
    benchmark.add_argument("--level", type=float, default=0.9)
    _rollout_options(benchmark, paths=16)
    _source_options(benchmark)

    cluster = commands.add_parser(
        "cluster", help="Cluster completed cases or exact sequence variants"
    )
    cluster.add_argument("log", type=Path)
    cluster.add_argument("--clusters", type=int, required=True)
    cluster.add_argument("--variants", action="store_true")
    cluster.add_argument("--cutoff")
    cluster.add_argument("--sequence-only", action="store_true")
    cluster.add_argument("--business", action="store_true")
    _source_options(cluster)
    return parser


def _load(path: Path, args, configuration: dict):
    name = path.name.removesuffix(".gz").removesuffix(".xes")
    config = configuration.get(name, {})
    policy = dict(config.get("import", {}))
    if args.source_timezone:
        policy["source_timezone"] = args.source_timezone
        policy.pop("naive_wall_clock", None)
    if args.wall_clock and not policy.get("source_timezone"):
        policy["naive_wall_clock"] = True
    if args.complete_traces and "complete_traces" not in policy:
        policy["complete_traces"] = True
    if "use_global_defaults" in policy:
        policy["use_global_defaults"] = frozenset(
            tuple(key) for key in policy["use_global_defaults"]
        )
    log = load_xes(path, ImportPolicy(**policy))
    fields = (
        tuple(FieldSpec(**value) for value in config["fields"])
        if "fields" in config
        else local_fields(name, verified_at=config.get("verified_local_fields"))
    )
    cost = config.get("cost")
    if cost and "activities" in cost:
        cost = {
            **cost,
            "activities": tuple(tuple(activity) for activity in cost["activities"]),
        }
    rules = ProcessRules(
        fields,
        DeadlineRule(**config["deadline"]) if "deadline" in config else None,
        CostRule(**cost) if cost else None,
        {
            key: parse_cutoff(log, time)
            for key, time in config.get("administrative_cutoffs", {}).items()
        },
    )
    return log, rules


def _profile(log) -> dict:
    attributes = {"trace": Counter(), "event": Counter()}
    events = ties = ambiguous = 0
    activities = set()
    for case in log.cases.values():
        attributes["trace"].update(
            key for key, value in case.attributes.items() if value.present
        )
        previous = None
        for event in case.events:
            attributes["event"].update(
                key for key, value in event.attributes.items() if value.present
            )
            events += 1
            ambiguous += not event.time_valid
            ties += previous == event.time and event.time_valid
            previous = event.time if event.time_valid else None
            activities.add(event.activity)
    return {
        "process": log.process_key,
        "source_version": log.version,
        "classifier": log.classifier,
        "clock": log.clock,
        "source_timezone": log.source_timezone,
        "event_time_visibility_assumed": log.availability_assumed,
        "traces": len(log.cases),
        "events": events,
        "activity_keys": len(activities),
        "adjacent_zero_gaps": ties,
        "unresolved_event_times": ambiguous,
        "explicit_attribute_counts": attributes,
        "verified_closures": sum(
            bool(case.closure and not case.closure.assumed)
            for case in log.cases.values()
        ),
        "declared_complete_traces": sum(
            bool(case.closure and case.closure.assumed) for case in log.cases.values()
        ),
    }


def _config(args) -> RolloutConfig:
    return RolloutConfig(
        args.paths, args.max_events, args.horizon_hours * 3600, args.seed
    )


def _build_model(index, rules, args) -> Forecaster:
    settings = {
        "timing": not args.sequence_only,
        "business": args.business,
        "level": args.level,
    }
    if args.estimator == "process_tree":
        return ProcessTreeForecaster(index, **settings)
    if args.estimator == "competing_risks":
        return CompetingRisksForecaster(index, rules.administrative_cutoffs, **settings)
    if args.estimator == "random_forest":
        return TreeForecaster(index, seed=args.seed, **settings)
    return Forecaster(index, estimator=args.estimator, **settings)


def _forecast(forecast: Forecast) -> dict:
    return {
        "status": forecast.status,
        "context_version": forecast.context_version,
        "context_cases": forecast.context_cases,
        "context_scale_seconds": forecast.context_scale,
        "distinct_case_support": forecast.distinct_cases,
        "effective_case_support": forecast.effective_cases,
        "timing_coverage": forecast.timing_coverage,
        "timing_reference": forecast.timing_reference,
        "idle_seconds": forecast.idle_seconds,
        "survival_probability": forecast.survival_probability,
        "survival_timing_coverage": forecast.survival_timing_coverage,
        "unresolved_tail": forecast.unresolved_tail,
        "censoring_cases": forecast.censoring_cases,
        "wait_seconds": forecast.wait_interval(),
        "absolute_prediction": forecast.absolute_interval(),
        "activities": [
            {
                "activity": token,
                "probability": probability,
                "wait_seconds": forecast.wait_interval(token),
            }
            for token, probability in sorted(
                forecast.probabilities.items(), key=lambda pair: -pair[1]
            )
        ],
    }


def _report_rollout(rollout: Rollout) -> dict:
    level = rollout.first.level
    return {
        "horizon_seconds": rollout.horizon_seconds,
        "duration_kpi": rollout.duration_kpi,
        "completion_probability": rollout.completion_probability,
        "unresolved_share": rollout.unresolved_share,
        "stops": rollout.stops,
        "remaining_time_seconds": rollout.remaining_time(level=level),
        "remaining_time_bounds_seconds": rollout.remaining_time_bounds(level=level),
        "completion_dates": rollout.completion_dates(level=level),
        "completion_date_bounds": rollout.completion_date_bounds(level=level),
        "paths": [
            {
                "stop": path.stop,
                "elapsed_seconds": path.elapsed,
                "suffix": [
                    {
                        "activity": event.activity,
                        "wait_seconds": event.wait,
                        "time": event.time if rollout.absolute_time else None,
                    }
                    for event in path.suffix
                ],
            }
            for path in rollout.paths
        ],
    }


def _run_forecast(args, log, rules) -> dict:
    case = log.cases[args.case]
    cutoff = parse_cutoff(log, args.cutoff) if args.cutoff else None
    if args.start:
        if args.incomplete_cutoff:
            raise ValueError(
                "A verified START watermark supplies a complete initiation cutoff"
            )
        query = Query.at_start(case, cutoff)
    else:
        if cutoff is None and args.ordinal is not None:
            event = next(
                (event for event in case.events if event.ordinal == args.ordinal), None
            )
            if event is not None:
                cutoff = event.time
        if cutoff is None:
            raise ValueError("Supply --cutoff, a valid --ordinal or --start")
        query = Query.from_case(
            case,
            cutoff,
            ordinal=args.ordinal,
            complete_cutoff=not args.incomplete_cutoff,
        )

    index = PrefixIndex(log, Encoder(rules.fields, calendar=args.calendar))
    model = _build_model(index, rules, args)
    forecast = model.forecast(query)
    report = {
        "process": log.process_key,
        "case": case.key,
        "clock": log.clock,
        "event_time_visibility_assumed": log.availability_assumed,
        "forecast": _forecast(forecast),
    }
    if args.similar:
        report["similar_prefixes"] = similar_prefixes(
            index,
            query,
            limit=args.similar,
            timing=not args.sequence_only,
            business=args.business,
        )
    condition = None
    if (args.condition_field is None) != (args.condition_value is None):
        raise ValueError("Supply --condition-field and --condition-value together")
    if args.condition_field:
        if args.condition_field not in {spec.name for spec in rules.fields}:
            raise ValueError("Condition field must be part of the business allowlist")
        condition = observed_value(
            args.condition_field,
            json.loads(args.condition_value),
            activity=index.encoder.encode(query).state_token,
        )
    if args.wait_factor is not None or condition is not None:
        if args.paths <= 0:
            raise ValueError("A scenario requires a positive --paths")
        rule = rescale_wait(args.wait_factor) if args.wait_factor is not None else None
        comparison = compare_scenario(
            Simulator(model),
            query,
            Scenario("declared scenario", condition, rule),
            config=_config(args),
            deadline=rules.deadline,
            cost=rules.cost,
        )
        report["rollout"] = _report_rollout(comparison.baseline)
        report["kpis"] = comparison.baseline_kpis
        report["scenario"] = {
            "forecast": _forecast(comparison.scenario.first),
            "rollout": _report_rollout(comparison.scenario),
            "kpis": comparison.scenario_kpis,
            "median_kpi_differences": comparison.median_differences,
            "on_time_difference_bounds": comparison.on_time_difference_bounds,
        }
    elif args.paths:
        rollout = Simulator(model).run(query, _config(args))
        report["rollout"] = _report_rollout(rollout)
        report["kpis"] = predicted_kpis(
            query, rollout, deadline=rules.deadline, cost=rules.cost, level=args.level
        )
    return report


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Marker):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "infinity" if value > 0 else "-infinity"
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        configuration = json.loads(args.config.read_text()) if args.config else {}
        if args.command == "profile":
            profiles = [
                _profile(_load(path, args, configuration)[0]) for path in args.logs
            ]
            totals = {
                name: sum(profile[name] for profile in profiles)
                for name in (
                    "traces",
                    "events",
                    "adjacent_zero_gaps",
                    "unresolved_event_times",
                )
            }
            report = {"totals": totals, "processes": profiles}
        elif args.command == "benchmark":
            development = [
                _load(path, args, configuration) for path in args.development
            ]
            held_out = [_load(path, args, configuration) for path in args.held_out]
            options = BenchmarkOptions(
                history_fraction=args.history_fraction,
                max_cases=args.max_cases,
                anchors_per_case=args.anchors_per_case,
                modes=tuple(args.modes),
                methods=tuple(args.methods),
                calendar=args.calendar,
                interval_level=args.level,
                rollout_examples=args.rollout_examples,
                rollout=_config(args),
                forest_trees=args.forest_trees,
            )
            report = benchmark_transfer(
                [log for log, _ in development],
                [log for log, _ in held_out],
                options,
                rules={
                    log.process_key: rules for log, rules in (*development, *held_out)
                },
            )
        else:
            log, rules = _load(args.log, args, configuration)
            if args.command == "forecast":
                report = _run_forecast(args, log, rules)
            else:
                cluster = cluster_variants if args.variants else cluster_cases
                cutoff = parse_cutoff(log, args.cutoff) if args.cutoff else None
                report = {
                    "process": log.process_key,
                    "clustering": cluster(
                        log,
                        args.clusters,
                        cutoff=cutoff,
                        encoder=Encoder(rules.fields),
                        timing=not args.sequence_only,
                        business=args.business,
                    ),
                }
        output = json.dumps(_jsonable(report), indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output)
        else:
            print(output, end="")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"fm1: {error}\n")
    return 0
