import re

from fm1.reporting import _best_effects, _effect
from fm1.reporting import testing_report as render_evaluation


def test_color_follows_metric_direction_without_changing_alignment():
    report = {
        "log": "sample",
        "clock": "wall",
        "support_cases": 3,
        "query_cases": 4,
        "next_event": {
            "prefixes": 20,
            "timed_prefixes": 15,
            "candidate_coverage": 0.9,
            "unnamed_predictions": 1,
            "accuracy": 0.6,
            "empirical_accuracy": 0.5,
            "log_loss": 1.5,
            "empirical_log_loss": 1.25,
            "wait_mae_seconds": 10.001,
            "empirical_wait_mae_seconds": 10,
        },
        "completion": {
            "initial_visible_events": 0,
            "exact_accuracy": 0.25,
            "mean_edit_similarity": 0.5,
            "stops": {"end": 3, "unknown": 1},
        },
        "latency": {
            "context_ms": 5,
            "mean_forecast_ms": 0.2,
            "mean_completion_ms": 1,
        },
    }
    colored = render_evaluation(report, color=True)
    assert "\x1b[1;32m60.0%\x1b[0m" in colored
    assert "\x1b[31m50.0%\x1b[0m" in colored
    assert "\x1b[31m1.5000\x1b[0m" in colored
    assert "\x1b[1;32m1.2500\x1b[0m" in colored
    assert "\x1b[" not in next(
        line for line in colored.splitlines() if line.startswith("Conditional wait MAE")
    )
    assert re.sub(r"\x1b\[\d+(?:;\d+)*m", "", colored) == render_evaluation(report)


def test_diagnostics_bold_only_the_strongest_positive_effect_in_each_column():
    first = {
        "activity_log_loss": 0.04,
        "log_wait_mae": -0.02,
        "completion_edit_loss": None,
    }
    second = {
        "activity_log_loss": 0.02,
        "log_wait_mae": 0,
        "completion_edit_loss": 0.03,
    }
    strongest = _best_effects([{"benefit": first}, {"benefit": second}])
    assert _effect(first, strongest, color=True) == (
        "\x1b[1;32m+0.04000\x1b[0m",
        "\x1b[31m-0.02000\x1b[0m",
        "n/a",
    )
    assert _effect(second, strongest, color=True) == (
        "\x1b[32m+0.02000\x1b[0m",
        "+0.00000",
        "\x1b[1;32m+3.00 pp\x1b[0m",
    )
