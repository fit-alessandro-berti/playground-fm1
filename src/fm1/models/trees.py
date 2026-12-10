"""Scikit-Learn classification and timing regression for comparison."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction import DictVectorizer

from ..business import _transformed
from ..forecast import Forecaster, _pool
from ..index import Snapshot
from ..prefix import Prefix, ngram_key
from ..records import Query, Token


def _features(
    prefix: Prefix, snapshot: Snapshot, timing: bool, business: bool
) -> dict[str, float]:
    features = {
        f"gram:{key}": math.log1p(value) for key, value in prefix.ngrams.items()
    }
    for i, token in enumerate(prefix.recent):
        features[f"position:{i}:{ngram_key(token)}"] = 1.0
    features["progress"] = prefix.progress
    features["repeats"] = math.log1p(prefix.repeats)
    if timing:
        for i, gap in enumerate(prefix.gaps):
            if gap is not None:
                features[f"gap:{i}"] = math.log1p(gap / snapshot.scale)
                features[f"gap:{i}:present"] = 1.0
        if prefix.age is not None:
            features[f"age:{prefix.age_anchor}"] = math.log1p(
                prefix.age / snapshot.scale
            )
            features[f"age:{prefix.age_anchor}:present"] = 1.0
        if prefix.calendar:
            features["calendar:sin"], features["calendar:cos"] = prefix.calendar
    if business:
        for spec in snapshot.gower.specs:
            value = prefix.business[spec.name]
            if not value.observed:
                continue
            field = "business:" + spec.name
            features[field + ":present"] = 1.0
            if spec.numeric:
                activity = value.activity if spec.same_activity else None
                scale = snapshot.gower.scales.get((spec.name, activity))
                transformed = _transformed(value.value, spec)
                if scale and transformed is not None:
                    center, spread = scale
                    features[field] = max(
                        -3.0, min(3.0, (transformed - center) / spread)
                    )
            else:
                features[field + ":" + repr(value.value)] = 1.0
    return features


@dataclass(slots=True)
class _Fit:
    vectorizer: DictVectorizer
    classifier: RandomForestClassifier
    wait_vectorizer: DictVectorizer | None
    regressor: RandomForestRegressor | None
    case_weights: dict[int, float]
    labels: tuple[Token, ...]
    groups: dict[Token, list[int]]


class TreeForecaster(Forecaster):
    """Reweight empirical joint waits using class probabilities and log-wait regression."""

    def __init__(self, index, *, seed: int = 0, trees: int = 24, **options):
        super().__init__(index, estimator="suffix", **options)
        if trees < 1:
            raise ValueError("Forest size must be positive")
        self.seed = seed
        self.trees = trees
        self._models: WeakKeyDictionary = WeakKeyDictionary()

    def _fit(self, snapshot: Snapshot, started: bool) -> _Fit:
        indexes = snapshot.observed if started else snapshot.starts
        case_weights, _ = _pool(indexes, snapshot)
        labels = tuple(dict.fromkeys(snapshot.rows[i].activity for i in indexes))
        groups = defaultdict(list)
        classes = {token: i for i, token in enumerate(labels)}
        rows = []
        targets = []
        waits = []
        wait_rows = []
        wait_weights = []
        for i in indexes:
            row = snapshot.rows[i]
            features = _features(row.prefix, snapshot, self.timing, self.business)
            rows.append(features)
            groups[row.activity].append(i)
            targets.append(classes[row.activity])
            if row.delay is not None:
                wait_rows.append({**features, "target:" + ngram_key(row.activity): 1.0})
                waits.append(math.log1p(row.delay / snapshot.scale))
                wait_weights.append(case_weights[i])
        vectorizer = DictVectorizer()
        matrix = vectorizer.fit_transform(rows)
        classifier = RandomForestClassifier(
            n_estimators=self.trees,
            random_state=self.seed,
            max_depth=12,
        ).fit(matrix, targets, sample_weight=[case_weights[i] for i in indexes])
        wait_vectorizer = None
        regressor = None
        if waits:
            wait_vectorizer = DictVectorizer()
            regressor = RandomForestRegressor(
                n_estimators=self.trees,
                random_state=self.seed,
                max_depth=12,
            ).fit(
                wait_vectorizer.fit_transform(wait_rows),
                waits,
                sample_weight=wait_weights,
            )
        return _Fit(
            vectorizer,
            classifier,
            wait_vectorizer,
            regressor,
            case_weights,
            labels,
            groups,
        )

    def _weights(
        self, prefix: Prefix, snapshot: Snapshot, query: Query
    ) -> dict[int, float]:
        started = bool(prefix.count)
        if not (snapshot.observed if started else snapshot.starts):
            return {}
        fits = self._models.setdefault(snapshot, {})
        if started not in fits:
            fits[started] = self._fit(snapshot, started)
        fit = fits[started]
        features = _features(prefix, snapshot, self.timing, self.business)
        probabilities = fit.classifier.predict_proba(
            fit.vectorizer.transform([features])
        )[0]
        if fit.regressor is not None:
            class_rows = [
                {**features, "target:" + ngram_key(label): 1.0} for label in fit.labels
            ]
            centers = fit.regressor.predict(fit.wait_vectorizer.transform(class_rows))
        else:
            centers = np.zeros(len(fit.labels))
        weights = {}
        for class_index, probability in zip(fit.classifier.classes_, probabilities):
            if probability <= 0:
                continue
            label = fit.labels[class_index]
            group = {}
            for i in fit.groups[label]:
                delay = snapshot.rows[i].delay
                proximity = (
                    1.0
                    if delay is None
                    else math.exp(
                        -abs(math.log1p(delay / snapshot.scale) - centers[class_index])
                    )
                )
                group[i] = fit.case_weights[i] * proximity
            total = sum(group.values())
            weights.update(
                {i: probability * weight / total for i, weight in group.items()}
            )
        return weights
