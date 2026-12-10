import gzip
import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from fm1 import Case, load_xes
from fm1.cli import main
from fm1.episodes import Episode, partition, training_episodes


def write_log(path, labels):
    origin = datetime(2025, 1, 1, tzinfo=UTC)
    traces = []
    for case in range(8):
        events = []
        for i, label in enumerate(labels):
            stamp = origin + timedelta(days=case, seconds=i * 10)
            events.append(f"""
              <event><string key="concept:name" value="{label}"/>
                <date key="time:timestamp" value="{stamp.isoformat()}"/></event>""")
        traces.append(
            f'<trace><string key="concept:name" value="case-{case}"/>{"".join(events)}</trace>'
        )
    path.write_text("<log>" + "".join(traces) + "</log>")


def test_train_on_one_file_and_predict_an_unseen_file(tmp_path, capsys):
    write_log(tmp_path / "source.xes", ("a", "b", "c"))
    unseen = tmp_path / "unseen.xes"
    write_log(unseen, ("request", "review", "approval"))
    train_report = tmp_path / "train.json"
    assert (
        main(
            [
                "train",
                "--logs-dir",
                str(tmp_path),
                "--exclude-log",
                "unseen",
                "--episodes-per-log",
                "2",
                "--support-size",
                "2",
                "--output",
                str(train_report),
                "--color",
                "always",
            ],
            root=tmp_path,
        )
        == 0
    )
    training = capsys.readouterr()
    trained = json.loads(train_report.read_text())
    assert trained["training_logs"] == 1
    assert trained["training_episodes"] == 2
    assert trained["diagnostics"]["validation"]["logs"] == 1
    assert trained["fitted_log_wait_mae"] is not None
    assert "Feature importance" in training.out
    assert "Feature training evidence" in training.out
    assert "Log contribution" in training.out
    assert "\x1b[1;32m" in training.out
    assert "Preparing training logs" in training.err and "1/1" in training.err
    assert "source.xes:" in training.err and "training queries" in training.err
    assert "Fitting model" in training.err

    assert (
        main(
            [
                "test",
                str(unseen),
                "--support-case",
                "case-0",
                "--support-case",
                "case-1",
                "--query-case",
                "case-7",
                "--prefix-events",
                "1",
                "--format",
                "json",
                "--color",
                "always",
            ],
            root=tmp_path,
        )
        == 0
    )
    evaluation = capsys.readouterr()
    report = json.loads(evaluation.out)
    assert "\x1b[" not in evaluation.out
    assert "Scoring query cases" in evaluation.err and "1/1" in evaluation.err
    assert report["support_cases"] == 2 and report["query_cases"] == 1
    assert report["next_event"]["prefixes"] == 4
    assert report["next_event"]["accuracy"] == 1
    assert report["next_event"]["timed_prefixes"] == 2
    assert report["completion"]["exact_accuracy"] == 1
    assert report["cases"][0]["predicted_suffix"] == ["review", "approval"]
    test_report = tmp_path / "test.json"
    assert (
        main(
            ["test", str(unseen), "--output", str(test_report), "--no-progress"],
            root=tmp_path,
        )
        == 0
    )
    table = capsys.readouterr()
    assert "Next-event quality" in table.out and "Whole-case completion" in table.out
    assert "Conditional wait MAE" in table.out and not table.err
    assert "\x1b[" not in table.out
    assert json.loads(test_report.read_text())["query_cases"] == 3
    with pytest.raises(SystemExit) as failure:
        main(
            ["test", str(unseen), "--support-case", "case-7", "--query-case", "case-7"],
            root=tmp_path,
        )
    assert failure.value.code == 2
    assert "must be disjoint" in capsys.readouterr().err


def test_training_tasks_exclude_their_own_queries_and_the_test_split(tmp_path):
    source = tmp_path / "source.xes"
    write_log(source, ("a", "b", "c"))
    earlier, later = partition(load_xes(source), 0.7)
    episodes = list(
        training_episodes(
            earlier,
            repeats=5,
            support_size=4,
            query_size=4,
            rng=np.random.default_rng(42),
        )
    )
    future = {case.key for case in later}
    assert [case.key for case in later] == ["case-5", "case-6", "case-7"]
    assert len(episodes) == 5
    for episode in episodes:
        support = {case.key for case in episode.support}
        queries = {case.key for case in episode.queries}
        assert support.isdisjoint(queries | future) and queries.isdisjoint(future)
    same_case = Case(("a",))
    with pytest.raises(ValueError, match="disjoint"):
        Episode((same_case,), (same_case,))


def test_gzip_xes_retains_equal_time_events_and_masks_ambiguous_clocks(tmp_path):
    path = tmp_path / "clock.xes.gz"
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.write("""<log xmlns="http://www.xes-standard.org/">
        <trace><string key="concept:name" value="first"/>
          <event><string key="concept:name" value="A"/>
            <date key="time:timestamp" value="2025-10-26T01:30:00"/></event>
          <event><string key="concept:name" value="B"/>
            <date key="time:timestamp" value="2025-10-26T01:30:00"/></event>
          <event><string key="concept:name" value="C"/>
            <date key="time:timestamp" value="2025-10-26T02:30:00"/></event>
        </trace></log>""")
    wall = load_xes(path)
    assert wall.clock == "wall"
    assert wall.cases[0].activities == ("A", "B", "C")
    assert wall.cases[0].wait(1) == 0 and wall.cases[0].wait(2) == 3600
    aware = load_xes(path, source_timezone="Europe/Berlin")
    assert aware.clock == "utc"
    assert aware.cases[0].wait(1) == 0 and aware.cases[0].wait(2) is None
