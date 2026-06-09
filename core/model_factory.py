"""Model factory. Maps `model.type` strings → constructor returning a
sklearn-style estimator with .fit(X, y, sample_weight=None) and .predict(X).

Optional deps (xgboost, torch) are LAZY-imported and surface a clear
error message when missing — same pattern Numerai uses.
"""
from __future__ import annotations
from typing import Callable


def build_model(model_type: str, model_params: dict) -> Callable:
    """Return a constructed model instance. Raises ImportError for missing optional deps."""
    if model_type == "LGBMRegressor":
        from models.lgbm import LGBMRegressorWrapper
        return LGBMRegressorWrapper(**model_params)

    if model_type == "XGBRegressor":
        try:
            from models.xgb import XGBRegressorWrapper
        except ImportError as exc:
            raise ImportError(
                "xgboost is required for XGBRegressor. "
                "Install with `pip install xgboost`."
            ) from exc
        return XGBRegressorWrapper(**model_params)

    if model_type == "Ridge":
        from models.ridge import RidgeWrapper
        return RidgeWrapper(**model_params)

    if model_type == "EnsembleAverage":
        from models.ensemble import EnsembleAverage
        return EnsembleAverage(**model_params)

    raise ValueError(
        f"Unknown model_type={model_type!r}. "
        "Register it in core/model_factory.py and add a wrapper under models/."
    )


def make_factory(model_type: str, model_params: dict) -> Callable[[], object]:
    """Return a zero-arg factory — what core/cv.py expects."""
    def _factory():
        return build_model(model_type, model_params)
    return _factory
