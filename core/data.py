"""US data fetch + universe construction + parquet caching.

Mirrors Numerai's `agents/code/data/build_full_datasets.py` pattern:
- one canonical "full" parquet
- one "downsampled" parquet for scout-phase iteration
- benchmark-model predictions parquet (analog of full_benchmark_models.parquet)

The pipeline only loads parquets — never calls FinLab directly. This keeps
training reproducible and lets you run experiments offline once data is built.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .constants import (
    DATA_DIR,
    DATE_COL,
    ERA_COL,
    ID_COL,
    UNIVERSE_SIZE_DEFAULT,
    UNIVERSE_DOWNSAMPLE_SIZE,
    ERA_DOWNSAMPLE_FACTOR,
)


# ---------------------------------------------------------------------------
# FinLab fetch helpers (only called by build_datasets.py)
# ---------------------------------------------------------------------------

def fetch_us_prices() -> dict[str, pd.DataFrame]:
    """Fetch raw US OHLCV from FinLab. Returns a dict of wide DataFrames."""
    from finlab import data
    data.set_market("us")
    return {
        "close": data.get("us_price:adj_close"),
        "open": data.get("us_price:adj_open"),
        "high": data.get("us_price:adj_high"),
        "low": data.get("us_price:adj_low"),
        "volume": data.get("us_price:volume"),
    }


def build_universe_mask(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    top_n: int = UNIVERSE_SIZE_DEFAULT,
    min_price: float = 5.0,
    rolling_window: int = 60,
    min_periods: int = 20,
    extreme_threshold: float = 0.5,
    extreme_lookback: int = 252,
) -> pd.DataFrame:
    """Defensible US universe mask. Same logic as the FinLab us-market skill.

    Steps:
      1. Rolling dollar-volume top-N (60-day mean, min_periods=20).
      2. Minimum price filter ($5).
      3. Rolling extreme-move exclusion (any stock with |daily return| >= 50%
         in the trailing 252 days is excluded from T+1 onward — rolling, not
         full-history, to avoid lookahead).
    """
    dollar_vol = (close * volume).rolling(rolling_window, min_periods=min_periods).mean()
    top_mask = dollar_vol.rank(axis=1, ascending=False, method="first") <= top_n

    price_mask = close > min_price

    rets = close.pct_change()
    extreme = rets.abs() >= extreme_threshold
    exclude = (
        extreme.rolling(extreme_lookback, min_periods=1).max().shift(1).fillna(0).astype(bool)
    )

    return (top_mask & price_mask & ~exclude).fillna(False)


# ---------------------------------------------------------------------------
# Era construction
# ---------------------------------------------------------------------------

def make_eras(index: pd.DatetimeIndex, rebalance_freq: str = "W-FRI") -> pd.Series:
    """Assign each date to a sequential era number based on rebalance period.

    Numerai uses int-coded eras (0001, 0002, ...). We do the same — each
    rebalance period (default weekly Friday) becomes one era.
    """
    periods = pd.Series(index, index=index).dt.to_period(_pandas_period(rebalance_freq))
    codes = periods.astype("category").cat.codes
    return codes.astype(int).rename(ERA_COL)


def _pandas_period(freq: str) -> str:
    """Map sim() resample freq to pandas Period freq."""
    mapping = {"W": "W", "W-FRI": "W-FRI", "M": "M", "ME": "M", "Q": "Q", "QE": "Q"}
    return mapping.get(freq, freq)


# ---------------------------------------------------------------------------
# Long-format builder
# ---------------------------------------------------------------------------

def wide_to_long(
    feature_dict: dict[str, pd.DataFrame],
    universe_mask: pd.DataFrame,
    eras: pd.Series,
) -> pd.DataFrame:
    """Stack wide (date × ticker) features into a long DataFrame indexed by
    (datetime, ticker) — same shape as Numerai parquet rows.

    Only rows where universe_mask is True are kept.
    """
    pieces = []
    common_index = universe_mask.index
    common_cols = universe_mask.columns
    masked = universe_mask.loc[common_index, common_cols]

    for name, df in feature_dict.items():
        aligned = df.reindex(index=common_index, columns=common_cols)
        stacked = aligned.where(masked).stack().rename(name)
        pieces.append(stacked)

    out = pd.concat(pieces, axis=1)
    out = out.dropna(how="all")
    out.index.names = [DATE_COL, ID_COL]
    out = out.reset_index()
    out[ERA_COL] = out[DATE_COL].map(eras)
    out = out.dropna(subset=[ERA_COL])
    out[ERA_COL] = out[ERA_COL].astype(int)
    return out


# ---------------------------------------------------------------------------
# Cached load
# ---------------------------------------------------------------------------

def full_data_path(version: str = "v1") -> Path:
    return DATA_DIR / version / "full.parquet"


def downsampled_data_path(version: str = "v1") -> Path:
    return DATA_DIR / version / "downsampled_full.parquet"


def benchmark_models_path(version: str = "v1") -> Path:
    return DATA_DIR / version / "full_benchmark_models.parquet"


def load_full_data(version: str = "v1", downsampled: bool = False) -> pd.DataFrame:
    path = downsampled_data_path(version) if downsampled else full_data_path(version)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m core.build_datasets` first."
        )
    return pd.read_parquet(path)


def load_benchmark_models(version: str = "v1") -> pd.DataFrame | None:
    path = benchmark_models_path(version)
    if not path.exists():
        return None
    return pd.read_parquet(path)


def downsample_eras(df: pd.DataFrame, factor: int = ERA_DOWNSAMPLE_FACTOR) -> pd.DataFrame:
    """Keep every Nth era — same trick Numerai uses for scout-phase iteration."""
    unique_eras = sorted(df[ERA_COL].unique())
    keep = set(unique_eras[::factor])
    return df[df[ERA_COL].isin(keep)].copy()
