"""Train and evaluate the shared case prediction model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from xml.etree.ElementTree import ParseError

import numpy as np
from tqdm import tqdm

from .context import FEATURE_NAMES, Context
from .episodes import Episode, partition, test_episode, training_episodes
from .model import Model
from .reporting import testing_report, training_report
from .samples import PrefixSamples, Samples
from .scoring import evaluate
from .xes import dataset_key, load_xes

MODEL_NAME = "model.fm1.json"
HISTORY_FRACTION = 0.7


def _parser(root: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fm1", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit shared coefficients across XES logs")
    train.add_argument("--logs-dir", type=Path, default=root / "event_logs")
    train.add_argument(
        "--exclude-log",
        action="append",
        default=[],
        metavar="NAME",
        help="Hold an entire log out of training. May be repeated",
    )
    train.add_argument("--episodes-per-log", type=int, default=3)
    train.add_argument("--support-size", type=int, default=96)
    train.add_argument("--queries-per-episode", type=int, default=48)
    train.add_argument("--prefixes-per-case", type=int, default=8)
    train.add_argument("--regularization", type=float, default=0.03)
    train.add_argument(
        "--validation-cases",
        type=int,
        default=16,
        help="Held-out query cases per log for diagnostics. Zero uses all",
    )
    train.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Fit the model without post-training diagnostics",
    )

    test = commands.add_parser(
        "test", help="Score query cases using examples from their log"
    )
    test.add_argument("log", type=Path)
    test.add_argument(
        "--support-size", type=int, default=96, help="Support case limit. Zero uses all"
    )
    test.add_argument(
        "--query-size",
        "--max-cases",
        type=int,
        default=128,
        help="Query case limit. Zero uses all",
    )
    test.add_argument(
        "--support-case",
        action="append",
        default=[],
        metavar="ID",
        help="Use this case as a supplied example. May be repeated",
    )
    test.add_argument(
        "--query-case",
        action="append",
        default=[],
        metavar="ID",
        help="Predict this case and include its result. May be repeated",
    )
    test.add_argument(
        "--prefixes-per-case", type=int, help="Limit next-event queries per case"
    )
    test.add_argument(
        "--prefix-events",
        type=int,
        default=0,
        help="Reveal this many events for whole-case completion",
    )
    test.add_argument(
        "--max-events", type=int, default=64, help="Generated continuation event cap"
    )
    for command in (train, test):
        command.add_argument("--model", type=Path, default=root / MODEL_NAME)
        command.add_argument(
            "--format",
            choices=("table", "json"),
            default="table",
            help="Format for the summary printed to stdout",
        )
        command.add_argument(
            "--color",
            choices=("auto", "always", "never"),
            default="auto",
            help="When to color table metrics",
        )
        command.add_argument(
            "--output", type=Path, help="Also write the JSON report to a file"
        )
        command.add_argument(
            "--source-timezone", help="IANA timezone for offset-free XES timestamps"
        )
        command.add_argument("--seed", type=int, default=0)
        command.add_argument(
            "--no-progress", action="store_true", help="Hide progress bars"
        )
    return parser


def _train(args: argparse.Namespace) -> dict:
    from .learning import fit_samples

    paths = sorted(
        path
        for path in args.logs_dir.iterdir()
        if path.is_file() and path.name.endswith((".xes", ".xes.gz"))
    )
    excluded = {dataset_key(name) for name in args.exclude_log}
    if unknown := excluded - {dataset_key(path) for path in paths}:
        raise ValueError(f"Unknown excluded logs: {', '.join(sorted(unknown))}")
    inputs = {path.resolve() for path in paths}
    if args.model.resolve() in inputs or (
        args.output is not None and args.output.resolve() in inputs
    ):
        raise ValueError("Model and report paths must differ from the input logs")
    paths = [path for path in paths if dataset_key(path) not in excluded]
    if args.prefixes_per_case < 1:
        raise ValueError("The number of training prefixes per case must be positive")
    if args.validation_cases < 0:
        raise ValueError("The number of validation cases must be nonnegative")
    batches: dict[str, Samples] = {}
    validation: dict[str, Episode] = {}
    start = perf_counter()
    logs = episode_count = 0
    with tqdm(
        paths,
        desc="Preparing training logs",
        unit="log",
        file=sys.stderr,
        disable=args.no_progress,
    ) as progress:
        for path in progress:
            log = load_xes(path, source_timezone=args.source_timezone)
            earlier, _ = partition(log, HISTORY_FRACTION)
            data = PrefixSamples()
            for episode in training_episodes(
                earlier,
                repeats=args.episodes_per_log,
                support_size=args.support_size,
                query_size=args.queries_per_episode,
                rng=np.random.default_rng(args.seed),
            ):
                context = Context(episode.support)
                data.add(context, episode.queries, max_prefixes=args.prefixes_per_case)
                episode_count += 1
            batches[path.name] = data.freeze()
            if not args.no_diagnostics and len(log.cases) > 1:
                validation[path.name] = test_episode(
                    log,
                    history_fraction=HISTORY_FRACTION,
                    support_size=args.support_size,
                    query_size=args.validation_cases,
                    seed=args.seed,
                )
            if data.count:
                logs += 1
                progress.write(
                    f"{path.name}: {data.count:,} training queries",
                    file=sys.stderr,
                )
            else:
                progress.write(
                    f"{path.name}: fewer than two training cases", file=sys.stderr
                )
    with tqdm(
        desc="Fitting model",
        unit="iter",
        file=sys.stderr,
        disable=args.no_progress,
    ) as progress:
        model, metrics = fit_samples(
            Samples.combine(batches.values()),
            regularization=args.regularization,
            on_iteration=None if args.no_progress else lambda _: progress.update(),
        )
    model.save(args.model)
    trained = perf_counter()
    diagnostics = {}
    if not args.no_diagnostics:
        from .diagnostics import diagnose

        with tqdm(
            total=len(FEATURE_NAMES) + len(batches),
            desc="Post-training diagnostics",
            unit="check",
            file=sys.stderr,
            disable=args.no_progress,
        ) as progress:
            diagnostics = {
                "diagnostics": diagnose(
                    model,
                    batches,
                    validation,
                    regularization=args.regularization,
                    max_prefixes=args.prefixes_per_case,
                    on_check_done=None if args.no_progress else progress.update,
                )
            }
        diagnostics["diagnostics_seconds"] = perf_counter() - trained
    return {
        "model": str(args.model),
        "training_logs": logs,
        "training_episodes": episode_count,
        "training_seconds": trained - start,
        "elapsed_seconds": perf_counter() - start,
        **metrics,
        **diagnostics,
    }


def _test(args: argparse.Namespace) -> dict:
    model = Model.load(args.model)
    log = load_xes(args.log, source_timezone=args.source_timezone)
    episode = test_episode(
        log,
        history_fraction=HISTORY_FRACTION,
        support_size=args.support_size,
        query_size=args.query_size,
        seed=args.seed,
        support_keys=args.support_case,
        query_keys=args.query_case,
    )
    with tqdm(
        total=len(episode.queries),
        desc="Scoring query cases",
        unit="case",
        file=sys.stderr,
        disable=args.no_progress,
    ) as progress:
        metrics = evaluate(
            model,
            episode,
            max_prefixes=args.prefixes_per_case,
            prefix_events=args.prefix_events,
            max_events=args.max_events,
            show_cases=bool(args.query_case),
            on_case_done=None if args.no_progress else progress.update,
        )
    return {"log": dataset_key(args.log), "clock": log.clock, **metrics}


def main(argv: list[str] | None = None, *, root: Path | None = None) -> int:
    parser = _parser(root if root is not None else Path.cwd())
    args = parser.parse_args(argv)
    try:
        if args.output is not None:
            inputs = [args.model] if args.command == "train" else [args.model, args.log]
            if any(args.output.resolve() == path.resolve() for path in inputs):
                raise ValueError(
                    "Report output must differ from the model and input log"
                )
        report = _train(args) if args.command == "train" else _test(args)
        if args.output is not None or args.format == "json":
            result = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            args.output.write_text(result, encoding="utf-8")
        if args.format == "json":
            print(result, end="")
        else:
            color = args.color == "always" or (
                args.color == "auto"
                and sys.stdout.isatty()
                and not os.getenv("NO_COLOR")
                and os.getenv("TERM") != "dumb"
            )
            render = training_report if args.command == "train" else testing_report
            print(render(report, color=color))
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        ParseError,
        RuntimeError,
    ) as error:
        parser.exit(2, f"{args.command}: {error}\n")
    return 0
