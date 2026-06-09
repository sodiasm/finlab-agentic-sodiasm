"""Experiment engine — runs a sweep of configs in one round, summarizes,
detects plateau, and tells you whether to keep iterating.

Mirrors Numerai's "round-based" experiment loop from the experiment-design skill.

Usage (programmatic):
    from core.experiment import run_round
    base = load_config("baselines/lgbm_baseline_small.py")
    variants = [
        {"data.feature_set": "all"},
        {"model.params.learning_rate": 0.005},
        {"model.params.n_estimators": 500},
        {"data.target_col": "target_zscore_5d"},
    ]
    run_round(base, variants, output_dir="experiments/round1_first_sweep")
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .pipeline import run_experiment
from .metrics import results_to_row


def apply_variant(base_cfg: dict, variant: dict) -> dict:
    """variant uses dot-paths like 'model.params.learning_rate'."""
    cfg = copy.deepcopy(base_cfg)
    for dotted, value in variant.items():
        parts = dotted.split(".")
        cur = cfg
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value
    # Update name to reflect what changed
    name_suffix = "_".join(
        f"{k.split('.')[-1]}-{str(v).replace('.', '')[:8]}" for k, v in variant.items()
    )
    cfg["_meta"]["config_name"] = f"{cfg['_meta']['config_name']}__{name_suffix}"
    return cfg


def run_round(
    base_cfg: dict,
    variants: list[dict],
    output_dir: str | Path,
    include_base: bool = True,
) -> pd.DataFrame:
    """Run base + each variant, return a comparison DataFrame, write summary."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    configs_to_run = ([base_cfg] if include_base else []) + [
        apply_variant(base_cfg, v) for v in variants
    ]

    for cfg in configs_to_run:
        name = cfg["_meta"]["config_name"]
        sub_dir = output_dir / name
        print(f"\n{'='*70}\nRUN: {name}\n{'='*70}")
        try:
            results = run_experiment(cfg, output_dir=sub_dir)
            rows.append(results_to_row(results, label=name))
        except Exception as e:
            print(f"[experiment] FAILED {name}: {e}")
            rows.append({"name": name, "error": str(e)})

    df = pd.DataFrame(rows)
    summary_path = output_dir / "summary.csv"
    df.to_csv(summary_path, index=False)
    print(f"\n[experiment] round summary → {summary_path}")
    print(df.to_string(index=False))
    return df


def plateau_reached(
    round_summaries: list[pd.DataFrame],
    primary_metric: str = "csc_last_n_mean",
    threshold: float = 2e-4,
    n_required: int = 2,
) -> bool:
    """Numerai's stop rule: if the last `n_required` rounds all FAILED to beat
    the best metric from earlier rounds by at least `threshold`, declare plateau.
    """
    if len(round_summaries) < n_required + 1:
        return False
    earlier = round_summaries[: -n_required]
    recent = round_summaries[-n_required:]
    best_earlier = max(
        df[primary_metric].max()
        for df in earlier
        if primary_metric in df.columns and not df.empty
    )
    # Plateau iff EVERY recent round failed to improve by `threshold`.
    return all(
        (df[primary_metric].max() - best_earlier) < threshold
        for df in recent
        if primary_metric in df.columns and not df.empty
    )
