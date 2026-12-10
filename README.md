# Transferable case prediction

Give the model completed example cases and it predicts another case from the same process. It can start at the beginning of a case or extend a visible prefix. One small learned model works across logs and activity vocabularies.

## Run

Python 3.11 or later is required.

```bash
python -m pip install -e '.[test]'
python train.py
python test.py event_logs/00001_o2c.xes.gz
```

Training writes the Git-ignored `model.fm1.json` in the repository root. The JSON contains shared coefficients and the numeric feature schema. Training uses the earlier cases of each log, ordered by initial event time when a common clock is available. Sampled training tasks divide those earlier cases into disjoint support and query sets. By default, testing supplies up to 96 examples from the earlier 70% of the given log and evaluates up to 128 cases from the rest. The split preserves an evaluation case on small logs. Use `--support-size 0 --query-size 0` on `test.py` to use the whole split.

To measure transfer to an unseen process, exclude its file when fitting.

```bash
python train.py --exclude-log production --model /tmp/transfer.json
python test.py event_logs/production.xes.gz --model /tmp/transfer.json
```

Supply case IDs to evaluate a specific task and see its predicted suffix.

```bash
python test.py event_logs/00001_o2c.xes.gz \
  --support-case Case_00000 --support-case Case_00354 \
  --query-case Case_00357 --prefix-events 2
```

The test tables include next-activity accuracy and log loss, candidate coverage, conditional wait error, and whole-case completion accuracy and edit similarity. Conditional wait error uses the observed next activity or the unnamed bucket when that activity falls outside the shortlist. The tables compare next-event metrics with the context-only empirical baseline.

Both commands print tables by default. Use `--format json` for JSON on stdout or `--output report.json` to save the JSON alongside the terminal report. Progress bars and training messages go to stderr. Use `--no-progress` to hide the bars.

Terminal tables use green for better results and positive diagnostic effects, and red for worse results and negative effects. Bold highlights comparison winners and the strongest positive effects per metric. Tied comparisons and unavailable values stay plain. Use `--color always` to retain color in redirected tables or `--color never` for plain output. Automatic coloring honors `NO_COLOR`.

## Training diagnostics

After fitting, training samples up to 16 held-out query cases per log and builds context from earlier cases. Each validation log gets equal weight. Use `--validation-cases` to change the sample size, with zero to use every held-out case. Use `--no-diagnostics` for a fitting-only run.

- **Feature importance** measures how held-out activity log loss, normalized log-wait error, and whole-case edit similarity change when one learned feature contribution is muted. The empirical context still supplies the candidates and baseline estimates. Wait errors use `log1p(wait / context scale)` so processes with different time scales can be compared. Whole-case similarity scores deterministic completions from the start of the case.
- **Feature training evidence** reports example counts, the number of supporting logs, the effective number of logs, and coefficient sign stability. An activity example counts when candidates within that prefix differ on the feature. A timing example counts when its training log has variation in that feature among timed prefixes. Counts are sampled training exposures. Effective logs use the inverse sum of squared per-log shares, so they fall when evidence is concentrated. Sign stability is the fraction of converged leave-one-log-out fits that retain the coefficient's sign. An estimate is unavailable for zero coefficients or when no comparison fits are available. Case completion uses both fitted tasks, so its feature impact appears in the ablation table.
- **Log contribution** refits the same model with one training log removed, then compares it with the full fit on fixed held-out cases from the other logs. Positive values mean the feature or log helped on the selected validation cases. Negative values mean it hurt. Correlated features can share credit.

## How it works

The context built from the supplied cases provides activity candidates and counts at several levels, including exact prefixes, recent transitions, and process-wide frequencies. For each candidate, the model sees numeric features such as relative frequency, repeated-activity patterns, progress against observed case lengths, and typical waits. Activity names serve as local equality keys. The fitted coefficients apply to new candidates assembled from new cases, and inference uses a bounded shortlist and small vector operations. An unnamed outcome accounts for activity outside that shortlist.

The feature set includes support across distinct cases, how far the current prefix is from each candidate’s typical position, and candidate-specific interactions with progress and consecutive repetition. Timing features track the mean, trend and coverage of the last four gaps and how those gaps align with a candidate’s expected wait. Context construction accumulates the new counts and position summaries as it reads the supplied cases. Each table caches up to eight ranked outcomes, and each prediction scores at most 32 candidates. Version 3 model files load with zero weights for the added features. Run `python train.py` to fit their weights.

Training fits a regularized conditional logistic model for activity choices and Scikit-Learn ridge regression for waits. The learned coefficients adjust the empirical estimates for each prefix. Waits are fitted relative to the median positive gap in the supplied cases and converted back to seconds for forecasts. Whole-case decoding follows observed branches when the supplied examples contain the visible prefix. It uses the learned next-event distribution directly for an unfamiliar prefix.

XES input uses `concept:name` and optional `time:timestamp`. Offset-free logs use within-file wall-clock time unless you set `--source-timezone`. A trace boundary supplies the end of a complete example in offline replay.

## Python API

```python
from fm1 import Case, Context, Model

model = Model.load("model.fm1.json")
context = Context([
    Case(("request", "review", "approve"), (0, 60, 120)),
    Case(("request", "review", "reject"), (0, 30, 180)),
])
prefix = Case(("request", "review"), (0, 45))

print(model.predict(context, prefix))
print(model.complete(context, prefix, max_events=20))
```

Build a context once and reuse it for repeated predictions. The `Case` API also accepts sequences without timestamps. For live use, supply completed cases available at the time of the request.
