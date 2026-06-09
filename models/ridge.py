"""Linear baseline (Ridge regression) — useful as a sanity check.
If LGBM beats Ridge by < 30 bps, something's wrong with your features.
"""
from __future__ import annotations
import numpy as np


class RidgeWrapper:
    def __init__(self, alpha: float = 1.0, **kwargs):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha, **kwargs)

    def fit(self, X, y, sample_weight=None):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))
