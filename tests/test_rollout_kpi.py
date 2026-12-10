from collections import Counter
from dataclasses import replace
from math import inf

import pytest
from test_prefix_forecast import at, make_case, make_log

from fm1 import Marker, Query
from fm1.anomaly import calibrate, delay_score, event_score
from fm1.forecast import Forecaster
from fm1.index import PrefixIndex
from fm1.kpi import DeadlineRule, compare_scenario, predicted_kpis
from fm1.records import Attribute
from fm1.rollout import RolloutConfig, Scenario, Simulator, rescale_wait


def test_sampled_first_joint_steps_and_order():
    past = [make_case("a", ("A", 0), ("B", 3)), make_case("b", ("A", 1), ("C", 6))]
    case = make_case("query", ("A", 100), ("D", 120))
    query = Query.from_case(case, at(100), ordinal=0)
    model = Forecaster(PrefixIndex(make_log(*past)), estimator="suffix_replay")
    result = Simulator(model).run(
        query, RolloutConfig(paths=1500, max_events=5, seed=2)
    )
    expected = Counter()
    for sample in result.first.samples:
        expected[sample.activity, sample.wait] += sample.probability
    counts = Counter(
        (path.suffix[0].activity, path.suffix[0].wait) for path in result.paths
    )
    for step, probability in expected.items():
        assert counts[step] / len(result.paths) == pytest.approx(probability, abs=0.04)
    assert result.completion_probability == 1
    assert all(
        [event.time for event in path.suffix]
        == sorted(event.time for event in path.suffix)
        for path in result.paths
    )
    assert all(path.suffix[-1].activity == Marker.END for path in result.paths)


def test_kpi_censoring_and_controlled_scenario():
    history = make_case("past", ("B", 5), start=0)
    case = make_case("query", ("A", 200), start=100)
    case = replace(
        case,
        attributes={"sla": Attribute("trace", "sla", "int", 8)},
        known_from={"sla": at(100)},
    )
    query = Query.from_case(case, at(100))
    sim = Simulator(
        Forecaster(PrefixIndex(make_log(history)), estimator="suffix_replay")
    )
    sla = DeadlineRule("sla", "verified_start", seconds_per_unit=1)
    result = compare_scenario(
        sim,
        query,
        Scenario("double wait", rule=rescale_wait(2)),
        config=RolloutConfig(paths=10, seed=0),
        deadline=sla,
    )
    assert result.baseline_kpis.on_time_bounds == (1, 1)
    assert result.scenario_kpis.on_time_bounds == (0, 0)
    assert result.on_time_difference_bounds == (-1, -1)
    assert result.median_differences["remaining_time"] == 5
    censored = sim.run(query, RolloutConfig(paths=2, seed=0, max_events=1))
    assert censored.stops == {"event_cap": 2}
    assert predicted_kpis(query, censored, deadline=sla).on_time_bounds == (0, 1)
    assert censored.remaining_time_bounds()[1].median == inf
    time_cap = sim.run(query, RolloutConfig(paths=2, seed=0, horizon_seconds=3))
    assert time_cap.deadline_bounds(at(103)) == (0, 0)


def test_anomaly_sources_and_unsupported_labels():
    history = make_case("past", ("A", 0), ("B", 5))
    case = make_case("query", ("A", 100))
    model = Forecaster(PrefixIndex(make_log(history)), estimator="suffix_replay")
    f = model.forecast(Query.from_case(case, at(100), ordinal=0))
    regular = event_score(f, ("B",), 5)
    altered = event_score(f, ("B",), 50)
    unseen = event_score(f, ("never",), 5)
    assert altered.timing_score == inf
    assert regular.timing_score == 0
    assert unseen.status == "unseen_activity"
    assert unseen.activity_score is None
    idle = model.forecast(Query.from_case(case, at(110)))
    ongoing = delay_score(idle)
    assert ongoing.ongoing_score == inf
    assert ongoing.wait == 10
    assert calibrate([[regular]]).flags(altered) == ("timing",)


def test_rollout_never_reveals_actual_future_trace_values():
    from fm1 import Encoder, FieldSpec

    history = make_case("past", ("B", 5), ("C", 10), start=0)
    case = make_case("query", ("A", 200), start=100)
    case = replace(
        case,
        attributes={"secret": Attribute("trace", "secret", "int", 99)},
        known_from={"secret": at(103)},
    )
    spec = FieldSpec("trace", "secret", "number", required_in_rollout=True)
    query = Query.at_start(case)
    model = Forecaster(
        PrefixIndex(make_log(history), Encoder([spec])), estimator="suffix_replay"
    )
    result = Simulator(model).run(query, RolloutConfig(paths=2, seed=2))
    assert result.stops == {"missing_inputs": 2}
    assert [path.suffix[0].activity for path in result.paths] == [("B",), ("B",)]


def test_date_only_deadline_records_resolution_on_a_declared_clock():
    from datetime import datetime

    from fm1 import Encoder, FieldSpec

    case = make_case("query", ("A", 0), start=0)
    case = replace(
        case,
        attributes={
            "due": Attribute(
                "trace",
                "due",
                "date",
                datetime.fromisoformat("2020-01-02"),
                raw="2020-01-02",
            )
        },
        known_from={"due": at(0)},
    )
    query = Query.from_case(case, at(0), ordinal=0)
    field = FieldSpec("trace", "due", "deadline", timezone="Europe/Berlin")
    value = Encoder([field]).encode(query).business[field.name]
    assert value.observed and value.resolution == "date" and value.value == 23 * 3600
    assert DeadlineRule("due", timezone="Europe/Berlin").resolve(query) == at(23 * 3600)
    assert DeadlineRule("due").resolve(query) is None
