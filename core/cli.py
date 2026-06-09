"""CLI entrypoint for training a single config.

Usage:
    PYTHONPATH=/opt/data/finlab-agentic .venv-finlab/bin/python -m core.cli \
        --config baselines/lgbm_baseline_small.py \
        --output-dir experiments/round0_baseline
"""
from __future__ import annotations
import argparse
from pathlib import Path

from .config import load_config
from .pipeline import run_experiment


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to .py config file")
    p.add_argument("--output-dir", default=None, help="Where to write predictions + results")
    args = p.parse_args()

    cfg = load_config(args.config)
    out = Path(args.output_dir) if args.output_dir else None
    results = run_experiment(cfg, output_dir=out)

    # Final one-line summary
    print()
    print("=" * 70)
    print(f"name: {cfg['_meta']['config_name']}")
    print(f"corr_mean:      {results['corr']['mean']:+.4f}")
    print(f"corr_sharpe:    {results['corr']['sharpe']:+.2f}")
    print(f"corr_last_n:    {results['corr_last_n']['mean']:+.4f}")
    if "csc" in results:
        print(f"csc_mean:       {results['csc']['mean']:+.4f}")
        print(f"csc_last_n:     {results['csc_last_n']['mean']:+.4f}")
        print(f"avg_corr_w_bm:  {results['avg_corr_with_benchmark']:+.4f}")
    print(f"max_drawdown:   {results['max_drawdown']:+.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
