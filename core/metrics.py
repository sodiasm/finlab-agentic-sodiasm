"""Metrics — corr, Sharpe, drawdown, and the CSC (Custom Signal Contribution).

CSC is our BMC analog:
  CSC = correlation(model_residual, target)
  where model_residual = model_pred − beta * benchmark_pred
  and beta = Cov(model_pred, benchmark_pred) / Var(benchmark_pred), per era.

This measures the unique signal in your model AFTER orthogonalizing against
the benchmark — exactly Numerai's BMC computation against v52_lgbm_ender20.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .constants import ERA_COL


# ---------------------------------------------------------------------------
# Per-era correlation
# ---------------------------------------------------------------------------

def per_era_spearman(df: pd.DataFrame, pred_col: str, target_col: str) -> pd.Series:
    """Returns a Series indexed by era with the per-era Spearman corr."""
    def _one(grp):
        a = grp[pred_col].values
        b = grp[target_col].values
        mask = ~(np.isnan(a) | np.isnan(b))
        if mask.sum() < 3:
            return np.nan
        # Suppress scipy warning for constant arrays
        if np.std(a[mask]) == 0 or np.std(b[mask]) == 0:
            return 0.0
        return spearmanr(a[mask], b[mask]).correlation
    return df.groupby(ERA_COL).apply(_one).rename("corr")


# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------

def summary_stats(per_era_corr: pd.Series) -> dict:
    s = per_era_corr.dropna()
    if s.empty:
        return {"mean": np.nan, "std": np.nan, "sharpe": np.nan, "n_eras": 0}
    mean = float(s.mean())
    std = float(s.std())
    return {
        "mean": mean,
        "std": std,
        "sharpe": float(mean / std * np.sqrt(52)) if std > 0 else np.nan,
        "min": float(s.min()),
        "max": float(s.max()),
        "n_eras": int(len(s)),
        "win_rate": float((s > 0).mean()),
    }


def cumulative_corr(per_era_corr: pd.Series) -> pd.Series:
    return per_era_corr.fillna(0).cumsum()


def max_drawdown(cum_corr: pd.Series) -> float:
    running_max = cum_corr.cummax()
    dd = cum_corr - running_max
    return float(dd.min())


# ---------------------------------------------------------------------------
# CSC: Custom Signal Contribution (BMC analog)
# ---------------------------------------------------------------------------

def custom_signal_contribution(
    df: pd.DataFrame,
    pred_col: str,
    benchmark_col: str,
    target_col: str,
) -> pd.Series:
    """Per-era CSC: corr between model residual (after orthogonalizing vs
    benchmark) and the target. Higher = more unique signal vs benchmark.
    """
    def _one(grp):
        p = grp[pred_col].values
        b = grp[benchmark_col].values
        t = grp[target_col].values
        mask = ~(np.isnan(p) | np.isnan(b) | np.isnan(t))
        if mask.sum() < 3:
            return np.nan
        p, b, t = p[mask], b[mask], t[mask]
        if np.std(b) == 0 or np.std(p) == 0:
            return 0.0
        # Orthogonalize p vs b (per-era beta)
        beta = np.cov(p, b, ddof=0)[0, 1] / np.var(b)
        residual = p - beta * b
        if np.std(residual) == 0:
            return 0.0
        return spearmanr(residual, t).correlation
    return df.groupby(ERA_COL).apply(_one).rename("csc")


# ---------------------------------------------------------------------------
# Full result bundle
# ---------------------------------------------------------------------------

def compute_results(
    df: pd.DataFrame,
    pred_col: str = "oof_pred",
    target_col: str = "target",
    benchmark_col: str | None = None,
    last_n_eras: int = 200,
) -> dict:
    """Build a complete result dict — mirrors Numerai's results.json shape."""
    corr = per_era_spearman(df, pred_col, target_col)
    cum = cumulative_corr(corr)
    out: dict = {
        "corr": summary_stats(corr),
        "corr_last_n": summary_stats(corr.tail(last_n_eras)),
        "max_drawdown": max_drawdown(cum),
        "cum_corr_final": float(cum.iloc[-1]) if not cum.empty else np.nan,
    }

    if benchmark_col and benchmark_col in df.columns:
        bench_corr = per_era_spearman(df, benchmark_col, target_col)
        avg_corr_with_bench = per_era_spearman(df, pred_col, benchmark_col).mean()
        csc = custom_signal_contribution(df, pred_col, benchmark_col, target_col)
        out["benchmark_corr"] = summary_stats(bench_corr)
        out["avg_corr_with_benchmark"] = float(avg_corr_with_bench)
        out["csc"] = summary_stats(csc)
        out["csc_last_n"] = summary_stats(csc.tail(last_n_eras))

    out["last_n_eras"] = last_n_eras
    return out


def results_to_row(results: dict, label: str) -> dict:
    """Flatten a results dict into a single row for a comparison table."""
    flat = {"name": label}
    for prefix in ("corr", "corr_last_n", "csc", "csc_last_n"):
        block = results.get(prefix, {}) or {}
        for k, v in block.items():
            flat[f"{prefix}_{k}"] = v
    flat["max_drawdown"] = results.get("max_drawdown")
    flat["cum_corr_final"] = results.get("cum_corr_final")
    flat["avg_corr_with_benchmark"] = results.get("avg_corr_with_benchmark")
    return flat
