"""Analysis CLI. Compare multiple experiment directories side-by-side and
generate a cumulative-corr plot — same pattern as Numerai's show_experiment.

Usage:
    python -m core.analysis show experiments/round1_horizon_sweep
    python -m core.analysis compare experiments/round0_baseline experiments/round1_*
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import pandas as pd

from .metrics import results_to_row


def _load_results(exp_dir: Path) -> dict | None:
    p = exp_dir / "results" / "results.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _load_per_era(exp_dir: Path) -> pd.DataFrame | None:
    p = exp_dir / "results" / "per_era.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, index_col=0)


def show(experiment_root: Path) -> None:
    """Show all sub-experiments inside one round directory."""
    rows = []
    for child in sorted(experiment_root.iterdir()):
        if not child.is_dir():
            continue
        results = _load_results(child)
        if results is None:
            continue
        rows.append(results_to_row(results, label=child.name))

    if not rows:
        # Try treating the root itself as one experiment
        results = _load_results(experiment_root)
        if results:
            rows.append(results_to_row(results, label=experiment_root.name))

    if not rows:
        print(f"No results found under {experiment_root}")
        return

    df = pd.DataFrame(rows)
    cols_of_interest = [
        "name",
        "corr_mean", "corr_sharpe",
        "corr_last_n_mean",
        "csc_mean", "csc_last_n_mean",
        "avg_corr_with_benchmark",
        "max_drawdown",
    ]
    cols_present = [c for c in cols_of_interest if c in df.columns]
    df = df[cols_present].sort_values(
        "csc_last_n_mean" if "csc_last_n_mean" in df.columns else "corr_mean",
        ascending=False,
    )
    print(df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))


def compare(experiment_dirs: list[Path], output_plot: Path | None = None) -> None:
    """Plot cumulative corr curves for a list of experiment directories."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(11, 6), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    for exp in experiment_dirs:
        per_era = _load_per_era(exp)
        if per_era is None or "cum_corr" not in per_era.columns:
            continue
        ax.plot(per_era.index, per_era["cum_corr"], label=exp.name, linewidth=1.4)

    ax.set_title("Cumulative per-era Spearman corr", color="#e6edf3")
    ax.set_xlabel("era", color="#e6edf3")
    ax.set_ylabel("cum_corr", color="#e6edf3")
    ax.tick_params(colors="#e6edf3")
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.grid(True, alpha=0.2, color="#30363d")
    ax.legend(loc="upper left", facecolor="#161b22", edgecolor="#30363d", labelcolor="#e6edf3")

    output_plot = output_plot or (experiment_dirs[0].parent / "compare_cum_corr.png")
    fig.tight_layout()
    fig.savefig(output_plot, dpi=140, facecolor=fig.get_facecolor())
    print(f"wrote {output_plot}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_show = sub.add_parser("show")
    p_show.add_argument("dir", type=Path)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("dirs", nargs="+", type=Path)
    p_cmp.add_argument("--out", type=Path, default=None)

    args = p.parse_args()
    if args.cmd == "show":
        show(args.dir)
    elif args.cmd == "compare":
        compare(args.dirs, output_plot=args.out)


if __name__ == "__main__":
    main()
