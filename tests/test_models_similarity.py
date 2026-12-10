from dataclasses import replace

import numpy as np
import pytest
from test_prefix_forecast import at, make_case, make_log

from fm1 import Marker, Query
from fm1.index import PrefixIndex
from fm1.models import CompetingRisksForecaster, ProcessTreeForecaster, TreeForecaster
from fm1.models.structure import advance, discover, enabled, nullable
from fm1.similarity import (
    cluster_cases,
    cluster_variants,
    process_distances,
    process_profile,
    variants,
)


def test_process_tree_recovers_parallel_order_and_constrains_enabled_work():
    activity = lambda value: (value,)
    source = [tuple(map(activity, names)) for names in ("SABT", "SBAT")]
    root = discover(source)
    after_start = advance(root, ("S",))
    assert enabled(after_start) == {("A",), ("B",)}
    assert enabled(advance(after_start, ("A",))) == {("B",)}
    assert not nullable(after_start)
    assert nullable(advance(advance(advance(after_start, ("A",)), ("B",)), ("T",)))
    past = [
        make_case(f"past{i}", *((name, 5 + j) for j, (name,) in enumerate(sequence)))
        for i, sequence in enumerate(source)
    ]
    running = make_case("running", ("S", 50), ("A", 52))
    q = Query.from_case(running, at(52), ordinal=1)
    f = ProcessTreeForecaster(PrefixIndex(make_log(*past))).forecast(q)
    assert f.probabilities == {("B",): 1.0}


def test_scikit_learn_forest_preserves_supported_labels_and_joint_delays():
    past = [
        make_case(f"past{i}", ("S", i), ("T", i + 5), ("U", i + 12)) for i in range(10)
    ]
    running = make_case("running", ("S", 100), ("T", 105))
    q = Query.from_case(running, at(100), ordinal=0)
    f = TreeForecaster(PrefixIndex(make_log(*past)), trees=12).forecast(q)
    assert f.probabilities[("T",)] == pytest.approx(1.0)
    assert f.wait_interval(("T",)).median == 5
    assert sum(f.probabilities.values()) == pytest.approx(1)


def test_open_cases_provide_censored_mass_only_after_administrative_cutoff():
    closed = make_case("closed", ("A", 0), ("B", 3))
    open_case = replace(make_case("open", ("A", 0)), closure=None)
    running = make_case("running", ("A", 100))
    model = CompetingRisksForecaster(
        PrefixIndex(make_log(closed, open_case)),
        {"open": at(25)},
    )
    before = model.forecast(
        Query.from_case(make_case("later", ("A", 20)), at(20), ordinal=0)
    )
    assert before.censoring_cases == 0
    q = Query.from_case(running, at(100), ordinal=0)
    after = model.forecast(q)
    assert after.censoring_cases == 1
    assert 0 < after.unresolved_tail < 1
    assert after.tail_through == 25
    assert sum(after.probabilities.values()) == pytest.approx(1)
    idle = model.forecast(Query.from_case(running, at(110)))
    assert idle.status == "unconditioned_activity_fallback"
    assert 0 < idle.survival_probability < 1
    assert idle.wait_interval() is None


def test_cluster_cases_variants_and_name_invariant_process_profiles():
    log = make_log(
        make_case("a", ("A", 0), ("A", 1), ("B", 3)),
        make_case("b", ("A", 5), ("A", 6), ("B", 8)),
        make_case("c", ("X", 0), ("Y", 3)),
    )
    groups = variants(log)
    assert groups[0].cases == ("a", "b")
    assert groups[0].median_gaps == (1, 2)
    result = cluster_cases(log, 2)
    assert result.labels[0] == result.labels[1] != result.labels[2]
    assert set(cluster_variants(log, 2).medoids) == {group.sequence for group in groups}
    renamed_cases = {}
    for case in log.cases.values():
        events = tuple(
            replace(e, activity=tuple("new:" + token for token in e.activity))
            for e in case.events
        )
        renamed_cases[case.key] = replace(case, events=events)
    renamed = replace(log, process_key="renamed", cases=renamed_cases)
    matrix = process_distances([process_profile(log), process_profile(renamed)])
    assert np.allclose(matrix, np.zeros((2, 2)))
    assert Marker.END not in groups[0].sequence
