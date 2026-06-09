"""LightGBM regressor wrapper. The reference model — same role as Numerai's
LGBMRegressor wrapper in agents/code/modeling/models/lgbm_regressor.py.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


class LGBMRegressorWrapper:
    """Thin sklearn-style wrapper around lightgbm.LGBMRegressor."""

    def __init__(self, **params):
        from lightgbm import LGBMRegressor
        # Sensible defaults if config didn't specify
        defaults = dict(verbose=-1, n_jobs=-1, random_state=1337)
        defaults.update(params)
        self.model = LGBMRegressor(**defaults)
        self.params = defaults

    def fit(self, X, y, sample_weight=None):
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model.predict(X)

    @property
    def feature_importances_(self):
        return getattr(self.model, "feature_importances_", None)
