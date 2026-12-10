"""Human-readable command-line reports for training and held-out evaluation."""

from __future__ import annotations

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
    widths = [max(map(len, column)) for column in zip(*rows)]

    def line(row):
        return "  ".join(
            value.ljust(width) if i == 0 else value.rjust(width)
            for i, (value, width) in enumerate(zip(row, widths))
        ).rstrip()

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


def _effect(benefit):
    return (
        _number(benefit["activity_log_loss"], "+.5f"),
        _number(benefit["log_wait_mae"], "+.5f"),
        _percent(benefit["completion_edit_loss"], delta=True),
    )


def _feature_name(feature: str) -> str:
    if feature in DISPLAY_FEATURES:
        return DISPLAY_FEATURES[feature]
    name = feature.removeprefix("log_").replace("_", " ").capitalize()
    return f"{name} (log)" if feature.startswith("log_") else name


def training_report(report: dict) -> str:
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
                    + (
                        "converged"
                        if report["activity_fit_converged"]
                        else "not converged"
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
                (
                    "Activity log loss ↓",
                    _number(report["fitted_log_loss"]),
                    _number(report["empirical_log_loss"]),
                ),
                (
                    "Normalized log-wait MAE ↓",
                    _number(report["fitted_log_wait_mae"]),
                    _number(report["empirical_log_wait_mae"]),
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
                    (
                        "Activity log loss ↓",
                        _number(fitted["activity_log_loss"]),
                        _number(empirical["activity_log_loss"]),
                    ),
                    (
                        "Normalized log-wait MAE ↓",
                        _number(fitted["log_wait_mae"]),
                        _number(empirical["log_wait_mae"]),
                    ),
                    (
                        "Case edit similarity ↑",
                        _percent(
                            1 - fitted["completion_edit_loss"]
                            if fitted["completion_edit_loss"] is not None
                            else None
                        ),
                        _percent(
                            1 - empirical["completion_edit_loss"]
                            if empirical["completion_edit_loss"] is not None
                            else None
                        ),
                    ),
                ],
            )
        )
        features = sorted(
            diagnostics["features"],
            key=lambda row: -max(abs(value or 0) for value in row["benefit"].values()),
        )
        sections.append(
            _table(
                "Feature importance · validation change when muting one learned feature",
                ("Feature", "Activity loss Δ", "Log-wait MAE Δ", "Case edit Δ"),
                [
                    (_feature_name(row["feature"]), *_effect(row["benefit"]))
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
                        *_effect(row["benefit"]),
                        {True: "ok", False: "unfinished", None: "n/a"}[
                            row["refit_converged"]
                        ],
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


def testing_report(report: dict) -> str:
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
                (
                    "Activity accuracy ↑",
                    _percent(next_event["accuracy"]),
                    _percent(next_event["empirical_accuracy"]),
                ),
                (
                    "Activity log loss ↓",
                    _number(next_event["log_loss"]),
                    _number(next_event["empirical_log_loss"]),
                ),
                (
                    "Conditional wait MAE ↓",
                    _duration(next_event["wait_mae_seconds"]),
                    _duration(next_event["empirical_wait_mae_seconds"]),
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
                    (f"Stops · {reason.replace('_', ' ')}", f"{count:,}")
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
