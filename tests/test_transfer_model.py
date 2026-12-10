import json

import numpy as np
import pytest

from fm1.cases import Case, Special
from fm1.context import (
    FEATURE_NAMES,
    FEATURE_NAMES_V3,
    MAX_CANDIDATES,
    MAX_TABLE_CANDIDATES,
    RECENT_GAPS,
    Context,
)
from fm1.learning import Episodes
from fm1.model import Model


def fit_example():
    context = Context(
        [
            Case(("start", "middle", "left"), (0, 3, 5)),
            Case(("enter", "middle", "right"), (1, 4, 9)),
        ]
    )
    episodes = Episodes()
    episodes.add(
        context,
        [
            Case(("start", "middle", "left"), (10, 13, 15)),
            Case(("enter", "middle", "right"), (40, 43, 48)),
        ],
    )
    model, stats = episodes.fit()
    assert stats["fitted_log_loss"] < stats["empirical_log_loss"]
    assert stats["timed_prefixes"] == 4
    return model


def test_vocabulary_and_time_unit_invariance(tmp_path):
    model = fit_example()
    output = tmp_path / "model.json"
    model.save(output)
    payload = json.loads(output.read_text())
    assert set(payload) == {
        "format",
        "features",
        "activity_weights",
        "wait_weights",
        "wait_intercept",
    }
    model = Model.load(output)
    history = [
        Case(("α", "β", "γ"), (0, 3, 5)),
        Case(("δ", "β", "ε"), (1, 4, 9)),
    ]
    prefix = Case(("α", "β"), (50, 53))
    translations = dict(zip("αβγδε", ("last", "<END>", "first", "anything", "别名")))

    def rename(case):
        return Case(
            tuple(translations[token] for token in case.activities),
            tuple(100 * time + 2000 for time in case.times),
        )

    original = model.predict(Context(history), prefix)
    swapped = model.predict(Context(map(rename, history)), rename(prefix))
    assert original[0].activity == "γ"
    assert [translations.get(row.activity, row.activity) for row in original] == [
        row.activity for row in swapped
    ]
    assert [row.probability for row in original] == pytest.approx(
        [row.probability for row in swapped]
    )
    assert [row.wait_seconds * 100 for row in original] == pytest.approx(
        [row.wait_seconds for row in swapped]
    )
    completion = model.complete(Context(history), prefix)
    assert completion.activities == ("γ",) and completion.status == "end"


def test_candidate_budget_and_unnamed_probability():
    context = Context(Case((label,)) for label in range(500))
    candidates = context.candidates(context.cursor())
    assert len(candidates.labels) <= MAX_CANDIDATES
    assert len(context._global.top) == MAX_TABLE_CANDIDATES
    assert context._global.top == (Special.END, *range(MAX_TABLE_CANDIDATES - 1))
    assert candidates.labels[-1] is Special.UNKNOWN
    np.testing.assert_allclose(candidates.prior.sum(), 1)
    results = Model.empirical().predict(context)
    assert results[0].activity is Special.UNKNOWN
    assert all(result.wait_seconds is None for result in results)


def test_shape_evidence_transfers_to_a_prefix_with_unseen_labels():
    context = Context(
        [
            Case(("A", "B", "A", "C")),
            Case(("D", "E", "D", "F")),
        ]
    )
    prefix = Case(("unseen-1", "unseen-2", "unseen-1"))
    candidates = context.candidates(context.cursor(prefix))
    i = candidates.labels.index("C")
    assert candidates.features[i, FEATURE_NAMES.index("log_exact_count")] == 0
    assert candidates.features[i, FEATURE_NAMES.index("shape_outcome_share")] > 0
    exact = context.candidates(context.cursor(Case(("A", "B", "A"))))
    assert (
        exact.features[
            exact.labels.index("A"),
            FEATURE_NAMES.index("candidate_occurrence_overflow"),
        ]
        > 0
    )


def test_completion_follows_a_compatible_case_even_with_repeat_biased_weights():
    evidence = Context([Case(("first", "next", "last"))])
    model = Model.empirical()
    model.activity_weights[FEATURE_NAMES.index("same_as_last")] = 1000.0
    prefix = Case(("first",))
    assert model.predict(evidence, prefix)[0].activity == "first"
    result = model.complete(evidence, prefix, max_events=3, seed=2)
    assert result.activities == ("next", "last")
    assert result.status == "end"


def test_distinct_case_support_and_position_features():
    context = Context(
        [Case(("a", "b", "a", "b", "a", "b")), Case(("a", "c")), Case(("a", "c"))]
    )
    candidates = context.candidates(context.cursor(Case(("a",))))
    b, c = candidates.features[[candidates.labels.index(label) for label in ("b", "c")]]
    for name in ("candidate_case_prevalence", "successor_case_prevalence"):
        i = FEATURE_NAMES.index(name)
        assert b[i] == pytest.approx(1 / 3)
        assert c[i] == pytest.approx(2 / 3)
    position = FEATURE_NAMES.index("candidate_position_distance")
    assert b[position] > c[position] == 0
    suffix = FEATURE_NAMES.index("suffix_1_share")
    assert b[suffix] > c[suffix]

    cursor = context.cursor(Case(("a", "b", "a", "a")))
    candidates = context.candidates(cursor)
    repeat = FEATURE_NAMES.index("log_repeat_run_length")
    novelty = FEATURE_NAMES.index("novelty_progress")
    assert candidates.features[candidates.labels.index("a"), repeat] == pytest.approx(
        np.log1p(2)
    )
    assert candidates.features[candidates.labels.index("b"), repeat] == 0
    assert candidates.features[candidates.labels.index("c"), novelty] > 0
    assert candidates.features[candidates.labels.index("b"), novelty] == 0


def test_recent_timing_window_keeps_observed_gaps_when_the_last_is_missing():
    context = Context([Case(("a", "b", "c"), (0, 4, 8))])
    prefix = Case(("a", "b", "a", "b", "a", "b", "a"), (0, 1, 3, 7, 15, 31, None))
    cursor = context.cursor(prefix)
    assert tuple(cursor.gaps) == (4, 8, 16, None)
    assert len(cursor.gaps) == RECENT_GAPS
    candidates = context.candidates(cursor)
    gaps = np.log1p(np.asarray([4, 8, 16]) / context.scale)
    features = candidates.features[candidates.labels.index("b")]
    assert features[FEATURE_NAMES.index("last_gap_known")] == 0
    assert features[FEATURE_NAMES.index("recent_gap_coverage")] == 0.75
    assert features[FEATURE_NAMES.index("recent_log_gap_mean")] == pytest.approx(
        gaps.mean()
    )
    assert features[FEATURE_NAMES.index("recent_log_gap_trend")] == pytest.approx(
        gaps[-1] - gaps[0]
    )


def test_v3_model_loads_with_legacy_probabilities(tmp_path):
    n = len(FEATURE_NAMES_V3)
    activity = np.linspace(-0.2, 0.2, n)
    timing = -activity
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps(
            {
                "format": 3,
                "features": FEATURE_NAMES_V3,
                "activity_weights": activity.tolist(),
                "wait_weights": timing.tolist(),
                "wait_intercept": 0.3,
            }
        )
    )
    model = Model.load(path)
    context = Context([Case(("a", "b", "c"), (0, 2, 4))])
    cursor = context.cursor(Case(("a", "b"), (0, 1)))
    candidates = context.candidates(cursor)
    logits = candidates.features[:, :n] @ activity + np.log(candidates.prior)
    weights = np.exp(logits - logits.max())
    np.testing.assert_allclose(model.probabilities(candidates), weights / weights.sum())
    waits = candidates.wait_prior + candidates.features[:, :n] @ timing + 0.3
    np.testing.assert_allclose(
        model.log_waits(candidates.features, candidates.wait_prior),
        np.clip(waits, 0, 40),
    )
