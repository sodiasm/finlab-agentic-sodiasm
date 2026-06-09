"""Era-based cross-validation with embargo.

Direct port of Numerai's numerai_cv.py:
  - Splits over ERAS (sequential blocks of dates), not individual rows.
  - Embargo: drops the eras immediately before the validation window from
    the training set, preventing leakage from overlapping forward returns.
  - Two modes:
      * "expanding"  — train uses all eras before the val window
      * "blocked"    — train uses all eras outside [val_start-embargo, val_end+embargo]
"""
from __future__ import annotations
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from .constants import ERA_COL


def _sorted_unique_eras(eras: Sequence) -> List[int]:
    return sorted(set(int(e) for e in eras))


def era_cv_splits(
    eras: Sequence[int],
    n_splits: int = 5,
    embargo: int = 4,
    mode: str = "expanding",
    min_train_eras: int = 52,
) -> List[Tuple[List[int], List[int]]]:
    """Return list of (train_eras, val_eras) tuples.

    Args:
        eras: full era series (with duplicates allowed — we dedupe).
        n_splits: number of CV folds.
        embargo: number of eras to drop between train and val windows.
        mode: "expanding" or "blocked".
        min_train_eras: skip a fold if the resulting train window is too short.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    if mode not in ("expanding", "blocked"):
        raise ValueError("mode must be 'expanding' or 'blocked'")

    eras_sorted = _sorted_unique_eras(eras)
    if n_splits > len(eras_sorted):
        raise ValueError(f"n_splits={n_splits} > number of unique eras={len(eras_sorted)}")

    fold_size = len(eras_sorted) // n_splits
    remainder = len(eras_sorted) % n_splits

    splits: List[Tuple[List[int], List[int]]] = []
    for i in range(n_splits):
        start = i * fold_size
        end = (i + 1) * fold_size + (remainder if i == n_splits - 1 else 0)
        val_eras = eras_sorted[start:end]
        if not val_eras:
            continue
        val_start, val_end = val_eras[0], val_eras[-1]

        if mode == "expanding":
            train_eras = [e for e in eras_sorted if e < val_start - embargo]
        else:  # blocked
            train_eras = [
                e for e in eras_sorted
                if e < val_start - embargo or e > val_end + embargo
            ]

        if len(train_eras) < min_train_eras:
            continue
        splits.append((train_eras, val_eras))

    return splits


def build_oof_predictions(
    long_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    model_factory,
    n_splits: int = 5,
    embargo: int = 4,
    mode: str = "expanding",
    min_train_eras: int = 52,
    sample_weight_col: str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Train per-fold and write OOF predictions into a new 'oof_pred' column.

    Returns the input DataFrame with two added columns:
      - oof_pred: out-of-fold model prediction
      - fold: which fold the row was a val member of (or -1)
    """
    df = long_df.copy()
    df["oof_pred"] = np.nan
    df["fold"] = -1

    splits = era_cv_splits(
        df[ERA_COL].unique(),
        n_splits=n_splits,
        embargo=embargo,
        mode=mode,
        min_train_eras=min_train_eras,
    )

    for fold_id, (train_eras, val_eras) in enumerate(splits):
        train_mask = df[ERA_COL].isin(train_eras) & df[target_col].notna()
        val_mask = df[ERA_COL].isin(val_eras)

        X_train = df.loc[train_mask, feature_cols]
        y_train = df.loc[train_mask, target_col]
        X_val = df.loc[val_mask, feature_cols]

        if verbose:
            print(
                f"[fold {fold_id}] train eras {train_eras[0]}–{train_eras[-1]} "
                f"({len(X_train)} rows), val eras {val_eras[0]}–{val_eras[-1]} "
                f"({len(X_val)} rows)",
                flush=True,
            )

        model = model_factory()
        fit_kwargs = {}
        if sample_weight_col and sample_weight_col in df.columns:
            fit_kwargs["sample_weight"] = df.loc[train_mask, sample_weight_col].values
        model.fit(X_train, y_train, **fit_kwargs)

        preds = model.predict(X_val)
        df.loc[val_mask, "oof_pred"] = preds
        df.loc[val_mask, "fold"] = fold_id

    return df
