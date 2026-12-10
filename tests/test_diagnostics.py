from dataclasses import asdict

import numpy as np
import pytest

from fm1 import Case, Context, Model
from fm1.context import FEATURE_NAMES
from fm1.diagnostics import Validation, diagnose
from fm1.episodes import Episode
from fm1.learning import fit_samples
from fm1.samples import PrefixSamples, Samples

REGULARIZATION = 0.03


def _batch(episode):
    collector = PrefixSamples()
    collector.add(Context(episode.support), episode.queries)
    return collector.freeze()


def test_feature_importance_and_evidence_use_distinct_signals():
    episode = Episode((Case(("a", "b", "c")),), (Case(("a", "b", "c")),))
    activity = np.zeros(len(FEATURE_NAMES))
    activity[FEATURE_NAMES.index("exact_share")] = 2.0
    model = Model(activity, np.zeros(len(FEATURE_NAMES)))
    report = diagnose(
        model,
        {"source": _batch(episode)},
        {"source": episode},
        regularization=REGULARIZATION,
        max_prefixes=8,
    )
    features = {row["feature"]: row for row in report["features"]}
    assert set(features) == set(FEATURE_NAMES)
    assert features["exact_share"]["benefit"]["activity_log_loss"] > 0
    assert features["exact_share"]["training"]["activity"]["examples"] == 4
    assert features["start"]["training"]["activity"]["examples"] == 0
    assert features["start"]["benefit"]["activity_log_loss"] == pytest.approx(0)
    assert features["exact_share"]["training"]["wait"]["examples"] == 0
    assert features["exact_share"]["benefit"]["log_wait_mae"] is None
    assert features["exact_share"]["training"]["activity"]["sign_stability"] is None
    assert report["logs"][0]["benefit"]["activity_log_loss"] is None


def test_log_contribution_refits_and_scores_only_other_logs():
    first = Episode(
        (Case(("a", "b", "c"), (0, 3, 5)), Case(("a", "d", "c"), (0, 4, 9))),
        (Case(("a", "b", "c"), (30, 34, 39)),),
    )
    second = Episode(
        (Case(("x", "y", "y", "z"), (0, 2, 4, 8)), Case(("x", "z"), (0, 9))),
        (Case(("x", "y", "y", "z"), (20, 22, 23, 24)),),
    )
    batches = {"first": _batch(first), "second": _batch(second)}
    model, _ = fit_samples(
        Samples.combine(batches.values()), regularization=REGULARIZATION
    )
    report = diagnose(
        model,
        batches,
        {"first": first, "second": second},
        regularization=REGULARIZATION,
        max_prefixes=8,
    )
    assert report["validation"]["logs"] == 2
    assert report["validation"]["timed_prefixes"] == 5
    assert all(row["other_validation_logs"] == 1 for row in report["logs"])
    reduced, _ = fit_samples(
        batches["second"], regularization=REGULARIZATION, warm_start=model
    )
    held_out = Validation.from_episode(second, 8)
    expected = held_out.score(reduced).minus(held_out.score(model))
    assert report["logs"][0]["benefit"] == pytest.approx(asdict(expected))
    evidence = next(
        row["training"] for row in report["features"] if row["feature"] == "exact_share"
    )
    assert evidence["activity"]["logs"] == 2
    assert 1 < evidence["activity"]["effective_logs"] <= 2
