"""Empirical competing risks with administrative right censoring."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime

from ..distance import prefix_distance
from ..forecast import Forecaster
from ..index import Snapshot
from ..prefix import Prefix
from ..records import Query


class CompetingRisksForecaster(Forecaster):
    """Weighted Aalen–Johansen transition incidence on matched landmark states.

    Only explicitly supplied administrative cutoffs contribute censoring.
    Ending an imported trace without closure never implies censoring at its
    last event. Open cases contribute exposure and no named transition.
    """

    def __init__(
        self,
        index,
        administrative_cutoffs: Mapping[str, datetime] | None = None,
        **options,
    ):
        super().__init__(index, **options)
        self.administrative_cutoffs = dict(administrative_cutoffs or {})
        for key, cutoff in self.administrative_cutoffs.items():
            if key not in index.log.cases:
                raise ValueError(f"Unknown censoring case {key!r}")
            if (cutoff.tzinfo is not None) != index.log.absolute_time:
                raise ValueError("Censoring cutoff must use the process clock")

    def _distribution(
        self,
        prefix: Prefix,
        snapshot: Snapshot,
        query: Query,
        history_cutoff: datetime,
    ) -> tuple[dict[int, float], float, float | None, int]:
        base = self._weights(prefix, snapshot, query)
        risks = defaultdict(list)
        timed_mass = 0.0
        for i, weight in base.items():
            wait = snapshot.rows[i].delay
            if wait is not None:
                risks[wait].append((i, weight))
                timed_mass += weight
        if not risks:
            return base, 0.0, None, 0

        censoring = defaultdict(float)
        cases = {snapshot.rows[i].ref.case.key for i in base}
        # Empirical weights sum to one. An equally close additional case
        # contributes exposure on the same per-case scale.
        unit = 1 / max(len(cases), 1)
        count = 0
        for key, cutoff in self.administrative_cutoffs.items():
            if (
                key == query.case.key
                or key not in self.index.history_cases
                or cutoff > history_cutoff
            ):
                continue
            case = self.index.log.cases[key]
            if case.closure and case.closure.available_at <= history_cutoff:
                continue
            observation = Query.from_case(case, cutoff)
            state = self.index.encoder.encode(observation)
            if state.idle is None or bool(state.count) != bool(prefix.count):
                continue
            if snapshot.condition and not snapshot.condition(state):
                continue
            distance = prefix_distance(
                prefix,
                state,
                snapshot.scale,
                timing=self.timing,
                business=snapshot.gower if self.business else None,
            )
            weight = unit * math.exp(-distance.value / self.tau) * distance.coverage
            if weight > 0:
                count += 1
                censoring[state.idle] += weight
        if not count:
            return base, 0.0, None, 0

        at_risk = timed_mass + sum(censoring.values())
        survival = 1.0
        weights = {}
        for wait in sorted(risks.keys() | censoring.keys()):
            events = risks[wait]
            event_mass = sum(weight for _, weight in events)
            if at_risk > 0 and events:
                for i, weight in events:
                    weights[i] = survival * weight / at_risk
                survival *= max(0.0, 1 - event_mass / at_risk)
            at_risk -= event_mass + censoring[wait]
        return weights, survival, max(risks.keys() | censoring.keys()), count
