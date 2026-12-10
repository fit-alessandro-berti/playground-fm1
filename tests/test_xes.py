from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fm1 import (
    Encoder,
    FieldSpec,
    ImportPolicy,
    Marker,
    Query,
    event_rows,
    load_xes,
    parse_cutoff,
)
from fm1.business import local_fields
from fm1.index import PrefixIndex
from fm1.prefix import case_anchors

LOGS = Path(__file__).parents[1] / "event_logs"
WALL_SOURCES = {"00001_o2c", "00006_quote2order", "00007_opp2quote", "00009_p2p"}
LIFECYCLE_SOURCES = {"activities_of_daily_living", "bpic2013_incidents"}


def test_local_log_profiles_match_architecture():
    files = sorted(LOGS.glob("*.xes.gz"))
    assert len(files) == 18
    cases = events = ties = 0
    for path in files:
        name = path.name.removesuffix(".xes.gz")
        log = load_xes(
            path,
            ImportPolicy(complete_traces=True, naive_wall_clock=name in WALL_SOURCES),
        )
        assert log.process_key == name
        assert log.absolute_time == (name not in WALL_SOURCES)
        assert len(log.classifier) == (2 if name in LIFECYCLE_SOURCES else 1)
        cases += len(log.cases)
        process_ties = 0
        roles = 0
        for case in log.cases.values():
            assert case.key and case.closure.assumed
            for event in case.events:
                assert event.activity[0] and event.time_valid
                if name[:1].isdigit():
                    assert (
                        event.attributes["amount"].present
                        and event.attributes["org:resource"].present
                    )
                if name == "bpic2020_request_for_payment":
                    assert event.event_id == event.attributes["id"].value
                roles += "role" in event.attributes
            events += len(case.events)
            process_ties += sum(
                a.time == b.time for a, b in zip(case.events, case.events[1:])
            )
        if name == "bpic2015_municipality_1":
            assert process_ties == 23556
        if name == "00009_p2p":
            assert roles == 2797
        ties += process_ties
        case = next(iter(log.cases.values()))
        mappings = local_fields(name)
        anchors = case_anchors(case, Encoder(mappings, calendar=True))
        assert len(anchors) == len(case.events) + 1
        assert anchors[0].prefix.state_token == Marker.START
        assert anchors[1].prefix.state_token == case.events[0].activity
        assert anchors[-1].activity == Marker.END
        assert anchors[-1].delay == 0
        assert (anchors[1].prefix.calendar is None) == (name in WALL_SOURCES)
        assert all(spec.scope == "event" for spec in mappings)
        if name == "production":
            service = anchors[1].prefix.business["event.duration:minutes.anchor"]
            assert service.observed and service.value == 379 * 60
    assert (cases, events, ties) == (19262, 326163, 32073)


def test_typed_scopes_arrival_sequence_and_verified_closure(tmp_path):
    path = tmp_path / "source.xes"
    path.write_text("""<log xmlns="http://www.xes-standard.org/">
        <string key="concept:name" value="the process"/>
        <global scope="event"><boolean key="priority" value="true"/></global>
        <trace>
            <string key="concept:name" value="case"/>
            <boolean key="closed" value="true"/>
            <date key="closure_known" value="2025-01-01T10:00:20Z"/>
            <date key="first" value="2025-01-01T10:00:00Z"/>
            <date key="category_known" value="2025-01-01T10:00:05Z"/>
            <int key="category" value="0"/>
            <event>
                <string key="concept:name" value="Complete"/>
                <date key="time:timestamp" value="2025-01-01T11:00:10+01:00"/>
                <date key="arrived" value="2025-01-01T10:00:15Z"/>
                <int key="seq" value="2"/>
                <boolean key="priority" value="false"/>
                <list key="items"><values><int key="pieces" value="3"/></values></list>
            </event>
            <event>
                <string key="concept:name" value="Start"/>
                <date key="time:timestamp" value="2025-01-01T10:00:10Z"/>
                <date key="arrived" value="2025-01-01T10:00:10Z"/>
                <date key="recorded" value="2025-01-01T10:00:19Z"/>
                <float key="amount" value="0"/>
                <int key="seq" value="1"/>
                <string key="lifecycle:transition" value="complete"/>
            </event>
        </trace></log>""")
    policy = ImportPolicy(
        availability_key="arrived",
        sequence_key="seq",
        start_key="first",
        closure_flag_key="closed",
        closure_available_key="closure_known",
        trace_known_keys={"category": "category_known"},
    )
    log = load_xes(path, policy)
    case = log.cases["case"]
    start, finish = case.events
    assert start.ordinal == 1 and finish.ordinal == 0
    assert finish.attributes["priority"].value is False
    assert "priority" not in start.attributes
    assert finish.attributes["items"].children[0].value == 3
    assert log.globals["event"]["priority"].value is True
    assert log.attributes["concept:name"].value == "the process"
    assert case.closure and not case.closure.assumed and not case.closure.time_valid
    assert not log.availability_assumed
    assert Query.from_case(case, start.time, ordinal=1).events == (start,)
    assert Query.from_case(case, finish.available_at).events == (start, finish)
    row = next(event_rows(log))
    assert row["case:concept:name"] == case.key
    assert row["concept:name"] == "Start" and row["ordinal"] == 1
    assert row["event_id"] == ("source", "case", 1)
    model = PrefixIndex(log)
    assert model.snapshot(finish.available_at).case_count == 0
    assert model.snapshot(case.closure.available_at).case_count == 1
    specs = (
        FieldSpec("trace", "category", "category"),
        FieldSpec(
            "event", "amount", "number", known_time_key="recorded", update_rule="latest"
        ),
    )
    anchors = case_anchors(case, Encoder(specs))
    assert anchors[1].delay == 0
    assert anchors[1].prefix.business[specs[0].name].value == ("int", 0)
    assert not anchors[-1].prefix.business[specs[1].name].observed
    assert anchors[-1].activity == Marker.END and anchors[-1].delay is None

    no_policy = load_xes(path)
    assert no_policy.cases["case"].closure is None
    defaults = load_xes(
        path, ImportPolicy(use_global_defaults=frozenset({("event", "priority")}))
    )
    attr = defaults.cases["case"].events[1].attributes["priority"]
    assert attr.value is True and not attr.present


def test_dst_ambiguity_masks_affected_gaps_and_wall_clock_requires_declaration(
    tmp_path,
):
    path = tmp_path / "clock.xes"
    times = ["2025-10-26T01:30:00", "2025-10-26T02:30:00", "2025-10-26T03:30:00"]
    body = "".join(
        f"""
        <event><string key="concept:name" value="A{i}"/>
        <date key="time:timestamp" value="{stamp}"/></event>"""
        for i, stamp in enumerate(times)
    )
    path.write_text(
        f'<log><trace><string key="concept:name" value="x"/>{body}</trace></log>'
    )
    with pytest.raises(ValueError, match="Naive timestamps"):
        load_xes(path)
    wall = load_xes(path, ImportPolicy(naive_wall_clock=True, complete_traces=True))
    assert not wall.absolute_time
    assert [row.delay for row in case_anchors(wall.cases["x"], Encoder())[1:]] == [
        3600,
        3600,
        0,
    ]
    timed = load_xes(
        path, ImportPolicy(source_timezone="Europe/Berlin", complete_traces=True)
    )
    case = timed.cases["x"]
    assert case.events[0].time == datetime(2025, 10, 25, 23, 30, tzinfo=UTC)
    assert [event.time_valid for event in case.events] == [True, False, True]
    assert [row.delay for row in case_anchors(case, Encoder())[1:]] == [None, None, 0]
    assert case.events[-1].time - case.events[0].time == timedelta(hours=3)
    with pytest.raises(ValueError, match="explicit UTC offset"):
        parse_cutoff(timed, times[1])
    assert parse_cutoff(timed, times[1] + "+01:00") == case.events[1].time
