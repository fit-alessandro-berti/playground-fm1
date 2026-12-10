from dataclasses import replace

import pytest
from test_prefix_forecast import at, make_case, make_log

from fm1 import Marker, Query
from fm1.business import FieldSpec
from fm1.evaluation import (
    BenchmarkOptions,
    ProcessRules,
    benchmark_log,
    benchmark_transfer,
    case_split,
    replay_points,
)
from fm1.records import Attribute
from fm1.rollout import RolloutConfig


def test_replay_preserves_ties_and_separates_clock_target_and_end():
    case = make_case("sample", ("A", 10), ("B", 10), ("C", 30), start=10)
    points = replay_points(make_log(case), ["sample"])
    starts = [point for point in points if point.mode == "start"]
    assert starts[0].query == Query.at_start(case)
    assert starts[0].wait == 0
    tied = [point for point in points if point.tied]
    assert len(tied) == 1 and tied[0].target == ("B",)
    clock = [point for point in points if point.mode == "clock"]
    assert len(clock) == 1 and clock[0].target == ("C",) and clock[0].wait == 20
    idle = [point for point in points if point.mode == "idle"]
    assert len(idle) == 1 and idle[0].query.cutoff == at(20) and idle[0].wait == 10
    assert points[-1].target == Marker.END


def test_every_comparator_uses_identical_replay_and_common_business_cohort():
    cases = []
    for i in range(12):
        case = make_case(
            f"c{i}", ("A", i * 20), ("B" if i % 2 else "C", i * 20), ("D", i * 20 + 4)
        )
        events = tuple(
            replace(
                event,
                attributes={
                    "role": Attribute("event", "role", "string", "R" if i % 3 else "S")
                },
            )
            for event in case.events
        )
        cases.append(replace(case, events=events))
    log = make_log(*cases)
    split = case_split(log)
    assert set(split.history).isdisjoint(split.evaluation)
    assert split.evaluation == ("c8", "c9", "c10", "c11")
    options = BenchmarkOptions(
        max_cases=2,
        anchors_per_case=2,
        rollout_examples=1,
        rollout=RolloutConfig(paths=2, max_events=5, seed=2),
        forest_trees=3,
    )
    rules = ProcessRules((FieldSpec("event", "role", "category"),))
    report = benchmark_log(log, options, rules=rules)
    assert len(report["methods"]) == 9
    for metrics in report["methods"].values():
        assert (
            metrics["one_step"]["all"]["prefixes"] == report["split"]["forecast_points"]
        )
        assert metrics["rollout"]["examples"] == 1
        assert metrics["one_step"]["tied"]["prefixes"] == 2
    assert report["business_common_prefixes"] > 0
    assert report["optional_fields"]["event.role.anchor"]["presence"] > 0
    assert report["variant_retrieval"]["known_variant_queries"] > 0
    with pytest.raises(ValueError, match="exactly one partition"):
        benchmark_transfer([log], [log], options)
    second = replace(log, source="second", process_key="different")
    # Transfer manifests require distinct files and namespaces. The empty
    # development point set makes duplicate process IDs easy to isolate.
    with pytest.raises(ValueError, match="exactly one partition"):
        benchmark_transfer([second], [second], options)


def test_cli_forecast_emits_durations_and_no_absolute_wall_clock_dates(tmp_path):
    import json
    from pathlib import Path

    from fm1.cli import main

    path = Path(__file__).parents[1] / "event_logs" / "00001_o2c.xes.gz"
    output = tmp_path / "forecast.json"
    assert (
        main(
            [
                "forecast",
                str(path),
                "Case_00357",
                "--ordinal",
                "2",
                "--wall-clock",
                "--complete-traces",
                "--estimator",
                "suffix_replay",
                "--paths",
                "2",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text())
    assert report["forecast"]["status"] == "ok"
    assert report["forecast"]["absolute_prediction"] is None
    assert report["forecast"]["wait_seconds"]["median"] >= 0
    assert report["rollout"]["duration_kpi"] == "time to recorded trace end"
    assert report["rollout"]["completion_dates"] is None
