"""XGBoost wrapper. Lazy-imported by model_factory only when used."""
from __future__ import annotations


class XGBRegressorWrapper:
    def __init__(self, **params):
        from xgboost import XGBRegressor
        defaults = dict(n_jobs=-1, random_state=1337, tree_method="hist", verbosity=0)
        defaults.update(params)
        self.model = XGBRegressor(**defaults)

    def fit(self, X, y, sample_weight=None):
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model.predict(X)
