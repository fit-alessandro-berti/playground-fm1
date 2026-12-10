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

The test report includes next-activity accuracy and log loss, candidate coverage, conditional wait error, and whole-case completion accuracy and edit similarity. It compares next-event metrics with the context-only empirical baseline. Use `--output` to save the JSON report.

Training shows progress through the logs and fitting iterations. Testing shows progress through query cases. Both write progress to stderr so stdout stays readable as JSON. Use `--no-progress` to hide the bars.

## How it works

The context built from the supplied cases provides activity candidates and counts at several levels, including exact prefixes, recent transitions, and process-wide frequencies. For each candidate, the model sees numeric features such as relative frequency, repeated-activity patterns, progress against observed case lengths, and typical waits. Activity names serve as local equality keys. The fitted coefficients apply to new candidates assembled from new cases, and inference uses a bounded shortlist and small vector operations. An unnamed outcome accounts for activity outside that shortlist.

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
