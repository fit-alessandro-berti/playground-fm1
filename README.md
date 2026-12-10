# Case-based event-log forecasting

This package implements the case-based baseline in [ARCHITECTURE.txt](ARCHITECTURE.txt). It forecasts the next activity and wait for an XES case at a supplied cutoff. It also simulates continuations, reports censored KPIs, retrieves similar prefixes, clusters cases and variants, and evaluates forecasts on held-out log files.

## Install

Python 3.11 or later is required.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

Scikit-Learn supplies sparse vectorization, cosine neighbor search, clustering distances and the random-forest comparator. The core forecast combines retrieved empirical activity–wait pairs with smoothed suffix tables.

## Run on the bundled logs

```bash
fm1 profile event_logs/*.xes.gz --wall-clock

fm1 forecast event_logs/00001_o2c.xes.gz Case_00357 \
  --ordinal 2 --complete-traces --wall-clock --business --similar 5

fm1 cluster event_logs/production.xes.gz --complete-traces --variants --clusters 3
```

Use `--cutoff` for a clock snapshot, `--ordinal` for event-by-event replay, or `--start` for a verified initiation watermark. Ordinals are the zero-based XML event positions. A clock snapshot consumes the whole visible timestamp group, and an ordinal can forecast a later event in the same group. Use `--paths 100 --horizon-hours 48 --max-events 30` to simulate paths. Add `--wait-factor 1.25` to compare a declared timing scenario from the same prefix.

- `--complete-traces` declares offline closure at the recorded trace end where verified closure is unavailable. The remaining-time KPI is labeled accordingly. A live import can use a verified closure timestamp or a verified closure flag with its visibility time. A flag alone leaves closure timing unknown.
- The four offset-free sources need a verified `--source-timezone` for absolute timestamps. `--wall-clock` declares a within-file replay assumption and omits absolute prediction dates and calendar features for those sources.
- Event time controls visibility when the source has no mapped arrival field. Map `availability_key` for recorded arrival times. Use `--incomplete-cutoff` when you cannot establish that the absence of a new event through the cutoff is observable.
- The two bundled lifecycle-sensitive logs use activity and transition together. Other sources default to activity name. A configured integer `sequence_key` can order timestamp ties, with XML position as the fallback.

## Python API

```python
from fm1 import Forecaster, ImportPolicy, PrefixIndex, Query, load_xes

log = load_xes(
    "event_logs/00001_o2c.xes.gz",
    ImportPolicy(complete_traces=True, naive_wall_clock=True),
)
case = log.cases["Case_00357"]
anchor = case.events[2]
query = Query.from_case(case, anchor.time, ordinal=anchor.ordinal)

forecast = Forecaster(PrefixIndex(log)).forecast(query)
print(forecast.probabilities)
print(forecast.wait_interval())
```

Activity keys are tuples. Reserved START and END markers have separate identities. Waits are seconds from the forecast’s stated timing reference. The forecast reports the distinct and effective history support, timing coverage and an explicit fallback status when the empirical idle tail has insufficient support. Rollouts expose the sampled steps, stop reasons and bounds for censored completion times and deadline probabilities.

| Package | Responsibilities |
| --- | --- |
| `fm1.xes`, `fm1.records` | Typed XES import, source policy, case observations, and flattened event rows |
| `fm1.prefix`, `fm1.business`, `fm1.distance` | Exact prefix encoding, allowlisted attributes, masked distances |
| `fm1.index`, `fm1.forecast` | Eligible history, sparse retrieval, backoff and joint forecasts |
| `fm1.rollout`, `fm1.kpi`, `fm1.anomaly` | Simulation, scenario rules, supported KPIs and calibrated scores |
| `fm1.similarity`, `fm1.models` | Case and process similarity, k-medoids, and comparator estimators |
| `fm1.evaluation` | Shared replay, temporal splits, coverage-aware metrics, and diagnostics |

## Business fields and source policies

Sequence and timing work without business inputs. Reviewed event mappings for the bundled sources are available through `fm1.business.local_fields`. Trace fields need a source-specific availability declaration. `ImportPolicy.trace_known_keys` maps each allowed trace field to its recorded known-from timestamp. `FieldSpec.known_time_key` does the same for an event field. `FieldSpec` also registers semantic type, units, update rules and feature role. Offset-free deadline values can use an explicit field `timezone`. Raw XES attributes remain available for inspection, including explicit presence and any mapped global defaults.

The CLI accepts a JSON file via `--config`. Each top-level key is the source filename without `.xes` and `.gz`. For example, a live export with verified start and closure timestamps can use this mapping when its source records those fields.

```json
{
  "orders": {
    "import": {
      "start_key": "start:timestamp",
      "closure_key": "closure:timestamp",
      "closure_available_key": "closure:recorded",
      "availability_key": "arrival:timestamp",
      "trace_known_keys": {"deadline": "deadline:recorded"}
    },
    "fields": [
      {"scope": "trace", "key": "deadline", "semantic_type": "deadline"},
      {"scope": "event", "key": "amount", "semantic_type": "number", "unit": "EUR"}
    ],
    "deadline": {"key": "deadline", "anchor": "absolute"}
  }
}
```

A `cost` rule declares the monetary field, unit and aggregation. A relative SLA can use `verified_start` or `first_observed_event` as its anchor when that matches the policy. Provide `administrative_cutoffs` as a map from case keys to credible observation timestamps to include open cases in the competing-risks estimator. Scenario results describe empirical conditioning or the supplied simulation rule.

## Evaluate

```bash
fm1 benchmark \
  --development event_logs/00001_o2c.xes.gz \
  --held-out event_logs/production.xes.gz \
  --complete-traces --wall-clock --max-cases 4 --anchors-per-case 3 \
  --rollout-examples 2 --paths 8 --output benchmark.json
```

The benchmark uses fixed settings across file partitions. Within each file, earlier cases form the history split, and history rows enter only after their closure is observable at each cutoff. Each comparison uses the same held-out cases and replay points. The report includes full-cohort and common-scored business comparisons, field presence, support, timing coverage, activity loss, and horizon-specific rollout and KPI scores. It includes known-variant retrieval and separate activity and timing anomaly scores from controlled injections. The Python API also evaluates documented anomalies and controlled scenario effects.

The comparators include first-order and suffix tables, recorded-suffix replay, a stochastic process tree with order-reversal evidence for parallel blocks, empirical competing risks with administrative censoring, and Scikit-Learn classification and timing regression. Remove the sampling flags to use every eligible replay point. Fitting the random forest separately at distinct temporal snapshots can make full-file comparisons expensive.
