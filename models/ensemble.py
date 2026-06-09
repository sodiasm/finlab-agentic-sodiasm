"""Simple ensemble averaging multiple sub-models. Demonstrates how to add a
composite model type without touching pipeline.py.

Config example:
    "model": {
        "type": "EnsembleAverage",
        "params": {
            "sub_models": [
                {"type": "LGBMRegressor", "params": {"n_estimators": 300, "learning_rate": 0.01}},
                {"type": "Ridge", "params": {"alpha": 5.0}},
            ],
            "weights": [0.7, 0.3],
        }
    }
"""
from __future__ import annotations
import numpy as np


class EnsembleAverage:
    def __init__(self, sub_models: list[dict], weights: list[float] | None = None):
        from core.model_factory import build_model
        self.models = [build_model(m["type"], m["params"]) for m in sub_models]
        if weights is None:
            weights = [1.0 / len(self.models)] * len(self.models)
        self.weights = np.asarray(weights, dtype=float)
        self.weights /= self.weights.sum()

    def fit(self, X, y, sample_weight=None):
        for m in self.models:
            m.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        preds = np.stack([m.predict(X) for m in self.models], axis=0)
        return (preds * self.weights[:, None]).sum(axis=0)
