"""Two detectors with different blind spots, and their combination."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from .dataset import Connections


class Encoder:
    """One-hot categories and log-scaled numbers. Byte counts span nine orders of magnitude."""

    def fit(self, data: Connections) -> Encoder:
        self.onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(data.categorical)
        return self

    def transform(self, data: Connections) -> np.ndarray:
        return np.hstack([np.log1p(data.numeric), self.onehot.transform(data.categorical)])


class HybridDetector:
    """A classifier for known attacks and an anomaly detector trained on normal traffic only.

    Both thresholds are set on held-out normal traffic, so max_false_alarms is a
    budget chosen by the operator and not a side effect of the default 0.5.
    """

    def __init__(self, max_false_alarms: float = 0.01, seed: int = 42) -> None:
        self.max_false_alarms = max_false_alarms
        self.seed = seed

    def fit(self, data: Connections) -> HybridDetector:
        index = np.arange(len(data))
        train, held_out = train_test_split(
            index, test_size=0.2, random_state=self.seed, stratify=data.is_attack)
        self.encoder = Encoder().fit(data.select(train))
        x, y = self.encoder.transform(data.select(train)), data.is_attack[train]

        self.classifier = HistGradientBoostingClassifier(random_state=self.seed).fit(x, y)
        self.anomaly = IsolationForest(n_estimators=200, random_state=self.seed).fit(x[~y])

        normal = data.select(held_out[~data.is_attack[held_out]])
        quantile = 1 - self.max_false_alarms
        self.thresholds = {name: float(np.quantile(score, quantile))
                           for name, score in self.scores(normal).items()}
        return self

    def scores(self, data: Connections) -> dict[str, np.ndarray]:
        x = self.encoder.transform(data)
        return {"classifier": self.classifier.predict_proba(x)[:, 1],
                "anomaly": -self.anomaly.score_samples(x)}

    def predict(self, data: Connections) -> dict[str, np.ndarray]:
        flags = {name: score > self.thresholds[name] for name, score in self.scores(data).items()}
        flags["hybrid"] = flags["classifier"] | flags["anomaly"]
        return flags
