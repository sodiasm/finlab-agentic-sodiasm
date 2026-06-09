# FinLab Agentic ML Framework for US Stocks

A Numerai-style agentic experiment framework, retargeted for FinLab US equities.

Inspired by `numerai/example-scripts`. Same philosophy:
- **Config-driven**: every experiment is a Python dict you can diff
- **Model-agnostic pipeline**: pipeline/CV/metrics never import a specific model
- **Scout → Scale**: cheap iteration on a downsampled universe, expensive runs only on winners
- **Rounds-based experimentation**: 4–5 single-variable configs per round, plateau detection stops you
- **Custom Signal Contribution (CSC)**: BMC equivalent — measures unique signal vs a benchmark model (default: momentum factor)

## Quick start

```bash
# 1. install
cd /opt/data/finlab-agentic
PYTHONPATH= /opt/data/scripts/.venv-finlab/bin/pip install lightgbm

# 2. build datasets (one-time, slow)
PYTHONPATH=/opt/data/finlab-agentic FINLAB_API_TOKEN=$YOUR_TOKEN \
  /opt/data/scripts/.venv-finlab/bin/python -m core.build_datasets

# 3. run a baseline
PYTHONPATH=/opt/data/finlab-agentic FINLAB_API_TOKEN=$YOUR_TOKEN \
  /opt/data/scripts/.venv-finlab/bin/python -m core.cli \
    --config baselines/lgbm_baseline_small.py \
    --output-dir experiments/round0_baseline

# 4. analyse
PYTHONPATH=/opt/data/finlab-agentic \
  /opt/data/scripts/.venv-finlab/bin/python -m core.analysis show experiments/round0_baseline
```

## Layout

```
finlab-agentic/
├── core/                   # model-agnostic pipeline
│   ├── config.py           # config loader (Python dict files)
│   ├── data.py             # FinLab US data fetch + universe + caching
│   ├── features.py         # feature engineering (technicals + fundamentals + alpha)
│   ├── labels.py           # forward returns, excess returns, ranked labels
│   ├── cv.py               # era-based expanding/blocked CV with embargo
│   ├── model_factory.py    # registry of model wrappers
│   ├── pipeline.py         # train/predict/score orchestration
│   ├── metrics.py          # corr_mean, CSC (BMC analog), Sharpe, drawdown
│   ├── experiment.py       # runs a config, writes predictions + results
│   ├── analysis.py         # report/plot CLI
│   ├── build_datasets.py   # one-time dataset builder (full + downsampled)
│   ├── cli.py              # `python -m core.cli`
│   └── constants.py
├── models/
│   ├── lgbm.py             # LightGBM regressor wrapper
│   ├── xgb.py              # XGBoost wrapper (lazy import)
│   └── ridge.py            # Ridge baseline (sklearn)
├── baselines/              # canonical configs to compare against
│   ├── lgbm_baseline_small.py
│   └── lgbm_baseline_deep.py
├── experiments/            # output goes here (gitignored)
└── articles/               # the 5-article companion series
    ├── 01-architecture.md
    ├── 02-pipeline-deep-dive.md
    ├── 03-experiment-engine.md
    ├── 04-code-reference.md
    └── 05-walkthrough.md
```
