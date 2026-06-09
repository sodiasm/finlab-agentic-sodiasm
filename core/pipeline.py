"""Pipeline orchestration. The only thing that touches data + model + metrics.

Stays model-agnostic — calls model_factory + cv + metrics. All complexity
about specific models lives in `models/*.py`.

Run via core.cli:
    python -m core.cli --config baselines/lgbm_baseline_small.py \
                       --output-dir experiments/round0_baseline
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import write_config_snapshot
from .constants import (
    DEFAULT_BENCHMARK_MODEL,
    DEFAULT_OUTPUT_DIR,
    ERA_COL,
    DATE_COL,
    ID_COL,
    TARGET_COL,
)
from .cv import build_oof_predictions
from .data import load_full_data, load_benchmark_models, downsample_eras
from .metrics import compute_results, per_era_spearman, cumulative_corr
from .model_factory import make_factory


def run_experiment(cfg: dict, output_dir: Path | None = None) -> dict:
    """Run a single config end-to-end. Writes predictions + results, returns results dict."""
    t0 = time.time()
    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR / cfg["_meta"]["config_name"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions").mkdir(exist_ok=True)
    (output_dir / "results").mkdir(exist_ok=True)
    (output_dir / "logs").mkdir(exist_ok=True)

    snapshot = write_config_snapshot(cfg, output_dir)
    print(f"[pipeline] config snapshot → {snapshot}")

    # --- load data ---------------------------------------------------------
    data_cfg = cfg["data"]
    version = data_cfg.get("data_version", "v1")
    downsampled = data_cfg.get("downsampled", False)
    df = load_full_data(version=version, downsampled=downsampled)
    print(f"[pipeline] loaded {'downsampled' if downsampled else 'full'} v{version}: "
          f"{len(df):,} rows, {df[ERA_COL].nunique()} eras")

    if downsampled and not df.empty:
        # Already downsampled at build time, but allow extra downsample on top
        extra = data_cfg.get("extra_era_downsample", 1)
        if extra > 1:
            df = downsample_eras(df, factor=extra)
            print(f"[pipeline] extra downsample by {extra}x → {df[ERA_COL].nunique()} eras")

    # Date window
    if "start_date" in data_cfg:
        df = df[df[DATE_COL] >= pd.Timestamp(data_cfg["start_date"])]
    if "end_date" in data_cfg:
        df = df[df[DATE_COL] <= pd.Timestamp(data_cfg["end_date"])]

    # --- attach benchmark predictions -------------------------------------
    bench_col = cfg.get("model", {}).get("benchmark_col") or DEFAULT_BENCHMARK_MODEL
    bench_df = load_benchmark_models(version=version)
    if bench_df is not None and bench_col in bench_df.columns:
        df = df.merge(
            bench_df[[DATE_COL, ID_COL, bench_col]],
            on=[DATE_COL, ID_COL],
            how="left",
        )
        print(f"[pipeline] attached benchmark column '{bench_col}'")
    else:
        print(f"[pipeline] WARNING benchmark '{bench_col}' not available; CSC will be skipped")
        bench_col = None

    # --- select target & features -----------------------------------------
    target_col = data_cfg.get("target_col", TARGET_COL)
    if target_col not in df.columns:
        raise ValueError(
            f"target_col={target_col} not in parquet. Available targets: "
            f"{[c for c in df.columns if c.startswith('target_')]}"
        )

    feature_set = data_cfg.get("feature_set", "small")
    feature_cols = _resolve_feature_cols(df, feature_set, cfg)
    print(f"[pipeline] feature_set={feature_set} ({len(feature_cols)} features), target={target_col}")

    # Drop rows missing target (label horizon NaNs at the end)
    df = df.dropna(subset=[target_col])
    print(f"[pipeline] after dropna(target): {len(df):,} rows")

    # --- preprocess --------------------------------------------------------
    prep = cfg.get("preprocessing", {}) or {}
    fill_value = prep.get("fill_na", 0.0)
    df[feature_cols] = df[feature_cols].fillna(fill_value)

    # --- model + CV --------------------------------------------------------
    model_cfg = cfg["model"]
    factory = make_factory(model_cfg["type"], model_cfg["params"])
    cv_cfg = cfg["training"]["cv"]
    df = build_oof_predictions(
        df,
        feature_cols=feature_cols,
        target_col=target_col,
        model_factory=factory,
        n_splits=cv_cfg["n_splits"],
        embargo=cv_cfg["embargo"],
        mode=cv_cfg["mode"],
        min_train_eras=cv_cfg.get("min_train_eras", 52),
        sample_weight_col=cv_cfg.get("sample_weight_col"),
    )

    # --- compute results ---------------------------------------------------
    results = compute_results(
        df,
        pred_col="oof_pred",
        target_col=target_col,
        benchmark_col=bench_col,
        last_n_eras=cv_cfg.get("last_n_eras", 200),
    )
    results["_meta"] = {
        "config_name": cfg["_meta"]["config_name"],
        "n_features": len(feature_cols),
        "n_eras": int(df[ERA_COL].nunique()),
        "n_rows": int(len(df)),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    # --- write outputs -----------------------------------------------------
    pred_path = output_dir / "predictions" / "oof_predictions.parquet"
    df[[DATE_COL, ID_COL, ERA_COL, target_col, "oof_pred", "fold"]].to_parquet(pred_path)

    results_path = output_dir / "results" / "results.json"
    results_path.write_text(json.dumps(results, indent=2, default=str))

    # Per-era corr CSV (for plotting / merging)
    per_era = per_era_spearman(df, "oof_pred", target_col).rename("corr")
    per_era_df = per_era.to_frame()
    if bench_col:
        per_era_df["benchmark_corr"] = per_era_spearman(df, bench_col, target_col)
        from .metrics import custom_signal_contribution
        per_era_df["csc"] = custom_signal_contribution(df, "oof_pred", bench_col, target_col)
    per_era_df["cum_corr"] = cumulative_corr(per_era_df["corr"])
    per_era_df.to_csv(output_dir / "results" / "per_era.csv")

    print(f"[pipeline] DONE in {results['_meta']['elapsed_sec']:.1f}s")
    print(f"[pipeline] corr_mean={results['corr']['mean']:.4f} sharpe={results['corr']['sharpe']:.2f}")
    if bench_col:
        print(f"[pipeline] csc_mean ={results['csc']['mean']:.4f}  (BMC analog)")

    return results


def _resolve_feature_cols(df: pd.DataFrame, feature_set: str, cfg: dict) -> list[str]:
    """Pick feature columns from the parquet based on naming convention."""
    # Parquet was built with both small + all columns. Pick based on set name.
    excludes = {DATE_COL, ID_COL, ERA_COL}
    target_cols = {c for c in df.columns if c.startswith("target_")}
    bench_cols = {c for c in df.columns if c.startswith("benchmark_") or c == cfg.get("model", {}).get("benchmark_col")}
    candidates = [c for c in df.columns if c not in excludes and c not in target_cols and c not in bench_cols]

    if feature_set == "all":
        return candidates

    # "small" = first 16 features (8 raw + 8 rank versions from feature_set_small)
    from .features import feature_set_small
    # Re-run on a dummy wide frame to get column names
    import numpy as np
    dummy = pd.DataFrame(np.ones((5, 5)))
    dummy_dict = {k: dummy for k in ("close", "open", "high", "low", "volume")}
    small_names = list(feature_set_small(dummy_dict).keys())
    return [c for c in candidates if c in small_names]
