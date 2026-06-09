"""One-time dataset builder. Fetches FinLab US data, computes features +
labels + benchmark predictions, writes 3 parquets to data/v1/.

This is the only module that imports finlab.
Run once, then pipeline.py reads parquets in subsequent experiments.

    PYTHONPATH=/opt/data/finlab-agentic FINLAB_API_TOKEN=*** \
      .venv-finlab/bin/python -m core.build_datasets
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import (
    DATA_DIR,
    DATE_COL,
    ERA_COL,
    ID_COL,
    ERA_DOWNSAMPLE_FACTOR,
    UNIVERSE_DOWNSAMPLE_SIZE,
    UNIVERSE_SIZE_DEFAULT,
)
from .data import (
    build_universe_mask,
    fetch_us_prices,
    make_eras,
    wide_to_long,
    full_data_path,
    downsampled_data_path,
    benchmark_models_path,
)
from .features import feature_set_all
from .labels import build_labels


def build(
    version: str = "v1",
    start: str = "2016-01-01",
    end: str | None = None,
    universe_size: int = UNIVERSE_SIZE_DEFAULT,
    universe_size_downsample: int = UNIVERSE_DOWNSAMPLE_SIZE,
    era_downsample_factor: int = ERA_DOWNSAMPLE_FACTOR,
    rebalance_freq: str = "W-FRI",
    horizons: tuple = (5, 21),
) -> None:
    out_dir = DATA_DIR / version
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- fetch + slice ----------------------------------------------------
    print("[build] fetching US prices from FinLab…")
    prices = fetch_us_prices()
    close = prices["close"]
    if end is None:
        end = str(close.index.max().date())
    print(f"[build] full price range: {close.index.min().date()} → {close.index.max().date()}")

    # --- universe ---------------------------------------------------------
    print(f"[build] building universe (top-{universe_size} by 60d dollar volume)…")
    universe = build_universe_mask(close, prices["volume"], top_n=universe_size)
    universe = universe.loc[start:end]
    # Trim columns to those that ever enter the universe (saves memory)
    keep_cols = universe.columns[universe.any(axis=0)]
    print(f"[build] universe: {len(universe)} dates × {len(keep_cols)} tickers ever-in")
    for k in prices:
        prices[k] = prices[k].loc[start:end, keep_cols]
    universe = universe[keep_cols]

    # --- eras -------------------------------------------------------------
    eras = make_eras(universe.index, rebalance_freq=rebalance_freq)
    print(f"[build] {eras.nunique()} eras (freq={rebalance_freq})")

    # --- features ---------------------------------------------------------
    print("[build] computing feature set 'all'…")
    feats_wide = feature_set_all(prices)

    # --- labels (multiple horizons) --------------------------------------
    print(f"[build] computing labels (horizons={horizons}, excess + zscore + binned)…")
    label_dict: dict[str, pd.DataFrame] = {}
    for h in horizons:
        for lt in ("excess", "zscore", "binned"):
            colname = f"target_{lt}_{h}d"
            label_dict[colname] = build_labels(
                prices["close"], eras, horizon_days=h, label_type=lt
            )
    # "Raw" target too
    label_dict[f"target_raw_5d"] = build_labels(prices["close"], eras, 5, "raw")

    # --- benchmark model: 126d momentum (cs-ranked) ----------------------
    print("[build] computing benchmark 'momentum_126d'…")
    from .features import momentum, cs_rank
    bench_wide = cs_rank(momentum(prices["close"], 126))
    bench_dict = {"momentum_126d": bench_wide}

    # --- combine + stack to long -----------------------------------------
    combined = {**feats_wide, **label_dict}
    print("[build] stacking wide → long…")
    long_df = wide_to_long(combined, universe, eras)

    bench_long = wide_to_long(bench_dict, universe, eras)
    bench_long = bench_long[[DATE_COL, ID_COL, "momentum_126d"]]

    print(f"[build] long rows: {len(long_df):,}")
    print(f"[build] bench rows: {len(bench_long):,}")

    # --- write -----------------------------------------------------------
    long_df.to_parquet(full_data_path(version))
    bench_long.to_parquet(benchmark_models_path(version))
    print(f"[build] wrote {full_data_path(version)}")
    print(f"[build] wrote {benchmark_models_path(version)}")

    # --- downsampled version --------------------------------------------
    print(f"[build] building downsampled (every {era_downsample_factor} eras, top-{universe_size_downsample})…")
    keep_eras = set(sorted(long_df[ERA_COL].unique())[::era_downsample_factor])
    ds = long_df[long_df[ERA_COL].isin(keep_eras)].copy()

    if universe_size_downsample < universe_size:
        # Per-era top-N by dollar volume
        if "logdv_20d" in ds.columns:
            ds = ds.sort_values([ERA_COL, "logdv_20d"], ascending=[True, False])
            ds = ds.groupby(ERA_COL).head(universe_size_downsample)

    ds.to_parquet(downsampled_data_path(version))
    print(f"[build] wrote {downsampled_data_path(version)} ({len(ds):,} rows)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", default="v1")
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--universe-size", type=int, default=UNIVERSE_SIZE_DEFAULT)
    args = p.parse_args()
    build(version=args.version, start=args.start, end=args.end, universe_size=args.universe_size)


if __name__ == "__main__":
    main()
