from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fm1 import Case, Closure, Event, ImportPolicy, Log, Marker, Query, load_xes
from fm1.business import FieldSpec, local_fields
from fm1.forecast import Forecaster, effective_size
from fm1.index import PrefixIndex
from fm1.prefix import Encoder, case_anchors, ngram_key

LOGS = Path(__file__).parents[1] / "event_logs"
ORIGIN = datetime(2020, 1, 1, tzinfo=UTC)


def at(seconds):
    return ORIGIN + timedelta(seconds=seconds)


def make_case(key, *points, start=None, verified=False):
    events = tuple(
        Event("demo", key, i, (activity,), at(time), at(time), {}, (key, str(i), i))
        for i, (activity, time) in enumerate(points)
    )
    end = events[-1].time if events else at(start)
    return Case(
        "demo",
        key,
        events,
        start=at(start) if start is not None else None,
        start_known_at=at(start) if start is not None else None,
        closure=Closure(end, end, not verified),
    )


def make_log(*cases):
    return Log(
        "demo",
        {case.key: case for case in cases},
        "fixture",
        ("concept:name",),
        "utc",
        None,
        {},
        {},
        True,
        "fixture",
    )


def test_worked_example():
    log = load_xes(
        LOGS / "00001_o2c.xes.gz",
        ImportPolicy(complete_traces=True, naive_wall_clock=True),
    )
    row = case_anchors(log.cases["Case_00000"], Encoder(local_fields(log.process_key)))[
        3
    ]
    assert row.prefix.recent == (Marker.PAD,) * 5 + (
        ("O_Submit_Order",),
        ("O_Validate",),
        ("O_Amend_Order",),
    )
    assert row.prefix.activity_mask == (False,) * 5 + (True,) * 3
    assert row.prefix.gaps[:5] == (None,) * 5
    assert tuple(round(gap) for gap in row.prefix.gaps[-2:]) == (2416, 3794)
    assert round(row.prefix.age) == 6210
    assert row.prefix.ngrams[ngram_key(("O_Validate",), ("O_Amend_Order",))] == 1
    assert row.prefix.business["event.amount.anchor"].value == 24.52
    assert row.prefix.business["event.org:resource.handoff"].value is True
    assert row.activity == ("C_Check_Credit",)
    assert row.delay == pytest.approx(1890.506715)
    assert row.ref.event.activity == row.activity
    assert not log.absolute_time


def test_visibility_exclusion_and_strict_synthetic_boundary():
    completed = make_case("past", ("A", 0), ("B", 5))
    simultaneous = make_case("same", ("A", 0), ("future", 10))
    verified = make_case("verified", ("A", 0), ("verified", 10), verified=True)
    visible_later = replace(completed, key="later", closure=Closure(at(5), at(11)))
    index = PrefixIndex(make_log(completed, simultaneous, verified, visible_later))
    snap = index.snapshot(at(10), exclude="past")
    assert {row.ref.case.key for row in snap.rows} == {"verified"}
    assert snap.case_count == 1
    assert snap.scale == 10
    assert snap.version != index.snapshot(at(11), exclude="past").version


def test_ties_idle_filter_and_joint_waits():
    a = make_case("a", ("A", 0), ("B", 0), ("C", 10))
    b = make_case("b", ("A", 1), ("D", 21))
    query = make_case("query", ("A", 100), ("unseen", 140))
    model = Forecaster(PrefixIndex(make_log(a, b, query)))
    f = model.forecast(Query.from_case(query, at(100), ordinal=0))
    assert f.probabilities[("B",)] > 0
    assert f.wait_interval(("B",)).median == 0
    assert sum(f.probabilities.values()) == pytest.approx(1)
    assert ("unseen",) not in f.context_labels
    assert f.timing_reference == "anchor"
    idle = model.forecast(Query.from_case(query, at(105)))
    assert idle.timing_reference == "cutoff"
    assert ("B",) not in idle.probabilities
    assert idle.wait_interval(("D",)).median == 15
    assert idle.absolute_interval(("D",))[0] == at(120)
    assert 0 < idle.survival_probability < 1
    tail = model.forecast(Query.from_case(query, at(130)))
    assert tail.status == "unconditioned_activity_fallback"
    assert tail.survival_probability == 0
    assert tail.wait_interval() is None
    assert sum(tail.probabilities.values()) == pytest.approx(1)


def test_tie_watermark_start_and_unknown_identity():
    case = make_case("past", ("A", 2), ("A", 2), ("first", 4), start=0)
    query = make_case("query", ("END", 100), ("OTHER", 100), ("END", 100), start=99)
    encoder = Encoder()
    clock = Query.from_case(query, at(100))
    step = Query.from_case(query, at(100), ordinal=0)
    assert len(clock.events) == 3 and len(step.events) == 1
    prefix = encoder.encode(clock)
    assert prefix.sequence == (("END",), ("OTHER",), ("END",))
    assert prefix.gaps[-2:] == (0, 0)
    assert prefix.gap_mask[-2:] == (True, True)
    assert prefix.sequence[0] != Marker.END
    f = Forecaster(PrefixIndex(make_log(case))).forecast(Query.from_case(query, at(99)))
    assert f.probabilities == {("A",): 1.0}
    assert f.wait_interval().median == 2
    unanchored = replace(query, start=None, start_known_at=None)
    f = Forecaster(PrefixIndex(make_log(case))).forecast(
        Query.from_case(unanchored, at(99))
    )
    assert f.probabilities == {("A",): 1.0}
    assert f.wait_interval() is None
    assert effective_size([1, 1, 1]) == 3


def test_business_availability_and_backoff_condition():
    from fm1.records import Attribute

    attr = Attribute("trace", "priority", "boolean", False)
    first = make_case("first", ("A", 0), ("B", 5))
    first = replace(
        first, attributes={"priority": attr}, known_from={"priority": at(1)}
    )
    second = make_case("second", ("A", 0), ("C", 10))
    second = replace(
        second, attributes={"priority": attr}, known_from={"priority": at(0)}
    )
    query = make_case("query", ("A", 100))
    spec = FieldSpec("trace", "priority", "boolean")
    encoder = Encoder([spec])
    rows = case_anchors(first, encoder)
    assert not rows[1].prefix.business[spec.name].observed
    assert rows[-1].prefix.business[spec.name].value is False
    model = Forecaster(PrefixIndex(make_log(first, second), encoder))
    f = model.forecast(
        Query.from_case(query, at(100), ordinal=0),
        condition=lambda prefix: prefix.business[spec.name].observed,
    )
    assert ("B",) not in f.probabilities
    assert f.context_cases == 2


def test_neighbors_cap_contributions_by_case_and_total_results():
    cases = [
        make_case(f"c{i}", *(("A", i * 10 + k) for k in range(8))) for i in range(75)
    ]
    running = make_case("run", ("A", 1000), ("A", 1001))
    index = PrefixIndex(make_log(*cases))
    query = Query.from_case(running, at(1001), ordinal=1)
    snapshot = index.snapshot(query.cutoff)
    matches = snapshot.nearest(index.encoder.encode(query))
    keys = [snapshot.rows[match.index].ref.case.key for match in matches]
    assert len(keys) == 64
    assert max(keys.count(key) for key in set(keys)) <= 3
