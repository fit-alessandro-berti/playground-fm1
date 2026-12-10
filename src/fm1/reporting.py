"""Human-readable command-line reports for training and held-out evaluation."""

from __future__ import annotations

import re

ANSI_STYLE = re.compile(r"\x1b\[\d+(?:;\d+)*m")
EFFECT_KEYS = ("activity_log_loss", "log_wait_mae", "completion_edit_loss")

DISPLAY_FEATURES = {
    "log_prior": "Empirical probability (log)",
    "start": "Start of case",
    "end": "End of case",
    "unknown": "Unnamed activity",
    "same_as_last": "Same as last activity",
    "log_prefix_length": "Prefix length (log)",
    "log_support_cases": "Support cases (log)",
    "last_log_gap": "Last observed gap (log)",
    "last_gap_known": "Last gap available",
    "wait_prior": "Empirical wait (log)",
    "end_length_hazard": "End frequency at this length",
}


def _table(title, headers, rows) -> str:
    rows = (headers, *(tuple(str(cell) for cell in row) for row in rows))

    def width(value):
        return len(ANSI_STYLE.sub("", value))

    widths = [max(map(width, column)) for column in zip(*rows)]

    def line(row):
        cells = []
        for i, (value, column_width) in enumerate(zip(row, widths)):
            padding = " " * (column_width - width(value))
            cells.append(value + padding if i == 0 else padding + value)
        return "  ".join(cells).rstrip()

    divider = "  ".join("-" * width for width in widths)
    return "\n".join((title, line(headers), divider, *(line(row) for row in rows[1:])))


def _number(value, spec=".4f", suffix="") -> str:
    return f"{value:{spec}}{suffix}" if value is not None else "n/a"


def _percent(value, *, delta=False) -> str:
    return _number(
        value * 100 if value is not None else None,
        "+.2f" if delta else ".1f",
        " pp" if delta else "%",
    )


def _duration(seconds) -> str:
    if seconds is None:
        return "n/a"
    for divisor, unit in ((86400, "d"), (3600, "h"), (60, "min")):
        if seconds >= divisor:
            return f"{seconds / divisor:,.2f} {unit}"
    return f"{seconds:,.2f} s"


def _paint(text, *, color, good, best=False) -> str:
    if not color:
        return text
    style = "32" if good else "31"
    if best:
        style = f"1;{style}"
    return f"\x1b[{style}m{text}\x1b[0m"


def _comparison(label, model, empirical, *, color, higher=False, display=_number):
    model_text, empirical_text = display(model), display(empirical)
    if (
        color
        and model is not None
        and empirical is not None
        and model_text != empirical_text
    ):
        model_wins = model > empirical if higher else model < empirical
        model_text = _paint(model_text, color=color, good=model_wins, best=model_wins)
        empirical_text = _paint(
            empirical_text, color=color, good=not model_wins, best=not model_wins
        )
    return label, model_text, empirical_text


def _best_effects(rows):
    return {
        key: max((row["benefit"][key] or 0 for row in rows), default=0)
        for key in EFFECT_KEYS
    }


def _effect(benefit, strongest, *, color):
    cells = []
    for key in EFFECT_KEYS:
        value = benefit[key]
        if key == "completion_edit_loss":
            text = _percent(value, delta=True)
            significant = value is not None and round(value * 100, 2) != 0
        else:
            text = _number(value, "+.5f")
            significant = value is not None and round(value, 5) != 0
        if significant:
            text = _paint(
                text,
                color=color,
                good=value > 0,
                best=value > 0 and value == strongest[key],
            )
        cells.append(text)
    return tuple(cells)


def _edit_similarity(loss):
    return _percent(1 - loss if loss is not None else None)


def _feature_name(feature: str) -> str:
    if feature in DISPLAY_FEATURES:
        return DISPLAY_FEATURES[feature]
    name = feature.removeprefix("log_").replace("_", " ").capitalize()
    return f"{name} (log)" if feature.startswith("log_") else name


def training_report(report: dict, *, color: bool = False) -> str:
    converged = report["activity_fit_converged"]
    sections = [
        _table(
            "Training summary",
            ("Metric", "Value"),
            [
                ("Model file", report["model"]),
                ("Training logs", f"{report['training_logs']:,}"),
                ("Training episodes", f"{report['training_episodes']:,}"),
                ("Training prefixes", f"{report['prefixes']:,}"),
                ("Candidate rows", f"{report['candidate_rows']:,}"),
                ("Timed training prefixes", f"{report['timed_prefixes']:,}"),
                (
                    "Activity fit",
                    f"{report['activity_fit_iterations']} iterations, "
                    + _paint(
                        "converged" if converged else "not converged",
                        color=color,
                        good=converged,
                    ),
                ),
                ("Training elapsed", _duration(report["training_seconds"])),
                ("Diagnostics elapsed", _duration(report.get("diagnostics_seconds"))),
            ],
        ),
        _table(
            "Training fit",
            ("Metric", "Model", "Empirical"),
            [
                _comparison(
                    "Activity log loss ↓",
                    report["fitted_log_loss"],
                    report["empirical_log_loss"],
                    color=color,
                ),
                _comparison(
                    "Normalized log-wait MAE ↓",
                    report["fitted_log_wait_mae"],
                    report["empirical_log_wait_mae"],
                    color=color,
                ),
            ],
        ),
    ]
    if diagnostics := report.get("diagnostics"):
        validation = diagnostics["validation"]
        fitted, empirical = validation["model"], validation["empirical"]
        sections.append(
            _table(
                f"Held-out validation · {validation['logs']:,} logs · {validation['cases']:,} cases "
                f"· {validation['prefixes']:,} prefixes · {validation['timed_prefixes']:,} timed",
                ("Metric", "Model", "Empirical"),
                [
                    _comparison(
                        "Activity log loss ↓",
                        fitted["activity_log_loss"],
                        empirical["activity_log_loss"],
                        color=color,
                    ),
                    _comparison(
                        "Normalized log-wait MAE ↓",
                        fitted["log_wait_mae"],
                        empirical["log_wait_mae"],
                        color=color,
                    ),
                    _comparison(
                        "Case edit similarity ↑",
                        fitted["completion_edit_loss"],
                        empirical["completion_edit_loss"],
                        color=color,
                        display=_edit_similarity,
                    ),
                ],
            )
        )
        features = sorted(
            diagnostics["features"],
            key=lambda row: -max(abs(value or 0) for value in row["benefit"].values()),
        )
        strongest_features = _best_effects(features)
        sections.append(
            _table(
                "Feature importance · validation change when muting one learned feature",
                ("Feature", "Activity loss Δ", "Log-wait MAE Δ", "Case edit Δ"),
                [
                    (
                        _feature_name(row["feature"]),
                        *_effect(row["benefit"], strongest_features, color=color),
                    )
                    for row in features
                ],
            )
        )
        sections.append(
            _table(
                "Feature training evidence · effective logs account for concentration",
                (
                    "Feature",
                    "Activity examples",
                    "Act. logs",
                    "Act. eff.",
                    "Act. stable",
                    "Wait examples",
                    "Wait logs",
                    "Wait eff.",
                    "Wait stable",
                ),
                [
                    (
                        _feature_name(row["feature"]),
                        *(
                            value
                            for task in ("activity", "wait")
                            for value in (
                                f"{row['training'][task]['examples']:,}",
                                row["training"][task]["logs"],
                                _number(row["training"][task]["effective_logs"], ".1f"),
                                _percent(row["training"][task]["sign_stability"]),
                            )
                        ),
                    )
                    for row in features
                ],
            )
        )
        strongest_logs = _best_effects(diagnostics["logs"])
        sections.append(
            _table(
                "Log contribution · validation change after refitting without that log",
                (
                    "Log",
                    "Fit prefixes",
                    "Timed",
                    "Activity feat.",
                    "Wait feat.",
                    "Other logs",
                    "Activity loss Δ",
                    "Log-wait MAE Δ",
                    "Case edit Δ",
                    "Refit",
                ),
                [
                    (
                        row["log"],
                        f"{row['training_prefixes']:,}",
                        f"{row['timed_prefixes']:,}",
                        row["variable_activity_features"],
                        row["variable_wait_features"],
                        row["other_validation_logs"],
                        *_effect(row["benefit"], strongest_logs, color=color),
                        "n/a"
                        if row["refit_converged"] is None
                        else _paint(
                            "ok" if row["refit_converged"] else "unfinished",
                            color=color,
                            good=row["refit_converged"],
                        ),
                    )
                    for row in diagnostics["logs"]
                ],
            )
        )
        sections.append(
            "Positive changes mean the feature or log helped. Negative changes mean it hurt.\n"
            "Sign stability measures agreement across converged leave-one-log-out fits. Activity evidence "
            "counts prefixes with differing candidates. Wait evidence counts timed rows from logs "
            "where the feature varies."
        )
    return "\n\n".join(sections)


def testing_report(report: dict, *, color: bool = False) -> str:
    next_event, completion, latency = (
        report["next_event"],
        report["completion"],
        report["latency"],
    )
    sections = [
        _table(
            f"Evaluation · {report['log']}",
            ("Metric", "Value"),
            [
                ("Clock", report["clock"]),
                ("Support cases", f"{report['support_cases']:,}"),
                ("Query cases", f"{report['query_cases']:,}"),
                ("Scored prefixes", f"{next_event['prefixes']:,}"),
                ("Timed prefixes", f"{next_event['timed_prefixes']:,}"),
                ("Candidate coverage", _percent(next_event["candidate_coverage"])),
                ("Unnamed predictions", f"{next_event['unnamed_predictions']:,}"),
            ],
        ),
        _table(
            "Next-event quality",
            ("Metric", "Model", "Empirical"),
            [
                _comparison(
                    "Activity accuracy ↑",
                    next_event["accuracy"],
                    next_event["empirical_accuracy"],
                    color=color,
                    higher=True,
                    display=_percent,
                ),
                _comparison(
                    "Activity log loss ↓",
                    next_event["log_loss"],
                    next_event["empirical_log_loss"],
                    color=color,
                ),
                _comparison(
                    "Conditional wait MAE ↓",
                    next_event["wait_mae_seconds"],
                    next_event["empirical_wait_mae_seconds"],
                    color=color,
                    display=_duration,
                ),
            ],
        ),
        _table(
            "Whole-case completion",
            ("Metric", "Value"),
            [
                ("Initially visible events", completion["initial_visible_events"]),
                ("Exact accuracy", _percent(completion["exact_accuracy"])),
                ("Mean edit similarity", _percent(completion["mean_edit_similarity"])),
                *(
                    (
                        f"Stops · {reason.replace('_', ' ')}",
                        _paint(f"{count:,}", color=color, good=reason == "end"),
                    )
                    for reason, count in sorted(completion["stops"].items())
                ),
            ],
        ),
        _table(
            "Latency",
            ("Metric", "Time"),
            [
                ("Context setup", _number(latency["context_ms"], ".3f", " ms")),
                (
                    "Mean next-event forecast",
                    _number(latency["mean_forecast_ms"], ".3f", " ms"),
                ),
                (
                    "Mean whole-case forecast",
                    _number(latency["mean_completion_ms"], ".3f", " ms"),
                ),
            ],
        ),
    ]
    for case in report.get("cases", ()):
        sections.append(
            f"Case {case['case']} · {case['stop'].replace('_', ' ')}\n"
            f"Visible          {' → '.join(case['visible']) or 'none'}\n"
            f"Observed suffix  {' → '.join(case['actual_suffix']) or 'none'}\n"
            f"Predicted suffix {' → '.join(case['predicted_suffix']) or 'none'}"
        )
    return "\n\n".join(sections)
