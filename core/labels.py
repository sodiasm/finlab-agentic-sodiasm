"""Label generation. Four flavours, all forward-looking and lookahead-safe.

Numerai analog:
  - return_raw         ~ Numerai's 'target' (raw forward return)
  - return_excess      ~ Numerai's cross-sectional rank target
  - return_zscore      ~ Numerai's per-era standardized target
  - return_binned      ~ Numerai's 5-bin nominal target (0, 0.25, ..., 1.0)

Per-era construction is critical: we compute the forward return for each
era end and rank/standardize WITHIN that era, never across eras.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def forward_return(close: pd.DataFrame, horizon_days: int = 5) -> pd.DataFrame:
    """Pure forward return: close[t+H] / close[t] - 1."""
    return close.shift(-horizon_days) / close - 1.0


def cross_sectional_excess(returns: pd.DataFrame) -> pd.DataFrame:
    """Subtract per-day cross-sectional mean."""
    return returns.sub(returns.mean(axis=1), axis=0)


def per_era_zscore(returns: pd.DataFrame, eras: pd.Series) -> pd.DataFrame:
    """Standardize returns within each era (date-bucket)."""
    df = returns.copy()
    out = pd.DataFrame(np.nan, index=df.index, columns=df.columns)
    # Group rows by era and standardize
    era_by_date = eras.reindex(df.index)
    for era_id, idx in era_by_date.groupby(era_by_date).groups.items():
        block = df.loc[idx]
        mean = block.stack().mean()
        std = block.stack().std()
        if std and not np.isnan(std):
            out.loc[idx] = (block - mean) / std
    return out


def per_era_binned(returns: pd.DataFrame, eras: pd.Series, n_bins: int = 5) -> pd.DataFrame:
    """Bin per-era returns into n quantiles, output in [0, 1]."""
    out = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    era_by_date = eras.reindex(returns.index)
    for era_id, idx in era_by_date.groupby(era_by_date).groups.items():
        block = returns.loc[idx]
        flat = block.stack()
        if flat.empty:
            continue
        ranks = flat.rank(pct=True)
        bins = (ranks * n_bins).clip(upper=n_bins - 1e-9).astype(int) / (n_bins - 1)
        out.loc[idx] = bins.unstack()
    return out


LABEL_TYPES = ("raw", "excess", "zscore", "binned")


def build_labels(
    close: pd.DataFrame,
    eras: pd.Series,
    horizon_days: int = 5,
    label_type: str = "excess",
    n_bins: int = 5,
) -> pd.DataFrame:
    """Single entry point. Returns wide (date × ticker) label DataFrame."""
    if label_type not in LABEL_TYPES:
        raise ValueError(f"Unknown label_type={label_type}. Use one of {LABEL_TYPES}")
    fwd = forward_return(close, horizon_days)
    if label_type == "raw":
        return fwd
    if label_type == "excess":
        return cross_sectional_excess(fwd)
    if label_type == "zscore":
        return per_era_zscore(fwd, eras)
    if label_type == "binned":
        return per_era_binned(fwd, eras, n_bins=n_bins)
    raise AssertionError("unreachable")
