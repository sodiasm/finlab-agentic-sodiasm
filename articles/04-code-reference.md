# 第 4 篇：Complete Code Reference

> Series: *FinLab Agentic ML for US Stocks*
> 4 / 5 — Code Reference

---

呢篇係 **single-source-of-truth reference**。所有 source files 嘅完整 listing、function signatures、config schema、CLI usage、output format。可以當 cheatsheet keep。

---

## 1. Filesystem Layout

```
/opt/data/finlab-agentic/
├── README.md
├── core/
│   ├── __init__.py
│   ├── constants.py
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── labels.py
│   ├── cv.py
│   ├── model_factory.py
│   ├── metrics.py
│   ├── pipeline.py
│   ├── experiment.py
│   ├── analysis.py
│   ├── build_datasets.py
│   └── cli.py
├── models/
│   ├── __init__.py
│   ├── lgbm.py
│   ├── xgb.py
│   ├── ridge.py
│   └── ensemble.py
├── baselines/
│   ├── lgbm_baseline_small.py
│   └── lgbm_baseline_deep.py
├── data/                       ← parquet output from build_datasets
│   └── v1/
│       ├── full.parquet
│       ├── downsampled_full.parquet
│       └── full_benchmark_models.parquet
└── experiments/                ← experiment output dirs
```

---

## 2. Setup

```bash
# 1. 一次性 install
PYTHONPATH= /opt/data/scripts/.venv-finlab/bin/pip install lightgbm scikit-learn scipy

# 2. Set FinLab token
echo 'FINLAB_API_TOKEN=YOUR_TOKEN_HERE#vip_m' >> ~/.hermes/.env

# 3. 一次性 build datasets (~5-15 min)
cd /opt/data/finlab-agentic
PYTHONPATH=. FINLAB_API_TOKEN="$(grep FINLAB_API_TOKEN ~/.hermes/.env | cut -d= -f2)" \
  /opt/data/scripts/.venv-finlab/bin/python -m core.build_datasets

# 4. Run a baseline
PYTHONPATH=. /opt/data/scripts/.venv-finlab/bin/python -m core.cli \
  --config baselines/lgbm_baseline_small.py \
  --output-dir experiments/round0_baseline

# 5. Analyse
PYTHONPATH=. /opt/data/scripts/.venv-finlab/bin/python -m core.analysis \
  show experiments/round0_baseline
```

---

## 3. Config Schema

每個 config = Python file exporting `CONFIG = {...}`。完整 schema：

```python
CONFIG = {
    "data": {
        "data_version": "v1",              # required — matches data/<version>/
        "downsampled": False,              # required — True for scout phase
        "extra_era_downsample": 1,         # optional — extra downsample factor
        "start_date": "2017-01-01",        # required
        "end_date": "2024-12-31",          # required
        "rebalance_freq": "W-FRI",         # required — pandas Period freq
        "feature_set": "small",            # required — "small" | "all"
        "target_col": "target_excess_5d",  # required — name of target column in parquet
    },
    "model": {
        "type": "LGBMRegressor",           # required — must be registered in model_factory.py
        "benchmark_col": "momentum_126d",  # optional — for CSC computation
        "params": {                        # required — model-specific kwargs (NO defaults from pipeline)
            "n_estimators": 300,
            "learning_rate": 0.02,
            "max_depth": 6,
            "num_leaves": 31,
            "min_data_in_leaf": 200,
            "colsample_bytree": 0.8,
            "subsample": 0.8,
            "subsample_freq": 1,
            "random_state": 1337,
        },
    },
    "preprocessing": {
        "fill_na": 0.0,                    # optional — default 0.0
    },
    "training": {
        "cv": {
            "enabled": True,               # required
            "n_splits": 5,                 # required
            "embargo": 4,                  # required — eras
            "mode": "expanding",           # required — "expanding" | "blocked"
            "min_train_eras": 52,          # optional — default 52
            "last_n_eras": 100,            # optional — for csc_last_n_mean computation
            "sample_weight_col": None,     # optional — column name with row weights
        },
    },
    "output": {
        "output_dir": "baselines/lgbm_baseline_small",  # optional — override
    },
}
```

### Available `model.type` values

| Type              | Wrapper            | Dependencies          |
|-------------------|--------------------|-----------------------|
| `LGBMRegressor`   | `models/lgbm.py`   | `lightgbm`            |
| `XGBRegressor`    | `models/xgb.py`    | `xgboost` (optional)  |
| `Ridge`           | `models/ridge.py`  | `sklearn`             |
| `EnsembleAverage` | `models/ensemble.py` | — (composes others) |

### Available target columns（build_datasets 出嚟）

| Column                | Horizon  | Type                        |
|-----------------------|----------|-----------------------------|
| `target_raw_5d`       | 5 days   | Raw forward return          |
| `target_excess_5d`    | 5 days   | Excess over cross-sectional mean |
| `target_zscore_5d`    | 5 days   | Per-era z-score             |
| `target_binned_5d`    | 5 days   | Per-era 5-bin quantile      |
| `target_excess_21d`   | 21 days  | Excess (monthly horizon)    |
| `target_zscore_21d`   | 21 days  | z-score (monthly)           |
| `target_binned_21d`   | 21 days  | binned (monthly)            |

---

## 4. CLI Reference

### `python -m core.build_datasets`

One-time dataset build. Reads FinLab US data, writes 3 parquets.

```
--version          str   default "v1" — output goes to data/<version>/
--start            str   default "2016-01-01"
--end              str   default = max date available
--universe-size    int   default 500 — top-N by 60d dollar volume
```

### `python -m core.cli`

Run one config end-to-end.

```
--config       str   REQUIRED — path to .py config
--output-dir   str   default = experiments/<config_name>
```

### `python -m core.analysis show <dir>`

Print a sorted table of all sub-experiments inside a round directory.

### `python -m core.analysis compare <dir1> <dir2> ...`

Generate dark-themed cumulative-corr plot comparing multiple experiments.

```
--out          str   default = first_dir/../compare_cum_corr.png
```

---

## 5. Public API Reference

### `core/config.py`

```python
def load_config(path: str | Path) -> dict
    """Load CONFIG dict from .py file. Validates top-level keys."""

def write_config_snapshot(cfg: dict, output_dir: Path) -> Path
    """Write JSON snapshot of cfg to output_dir/config_snapshot.json."""
```

### `core/data.py`

```python
def build_universe_mask(close, volume, top_n=500, min_price=5.0,
                        rolling_window=60, min_periods=20,
                        extreme_threshold=0.5, extreme_lookback=252) -> pd.DataFrame
    """Returns boolean (date × ticker) universe mask."""

def make_eras(index: pd.DatetimeIndex, rebalance_freq="W-FRI") -> pd.Series
    """Returns int-coded Series indexed by date."""

def wide_to_long(feature_dict, universe_mask, eras) -> pd.DataFrame
    """Stack wide DataFrames to long format with columns [datetime, ticker, era, *features]."""

def load_full_data(version="v1", downsampled=False) -> pd.DataFrame
def load_benchmark_models(version="v1") -> pd.DataFrame | None
def downsample_eras(df, factor=4) -> pd.DataFrame
```

### `core/features.py`

```python
# Wide-format feature builders (all take dict[str, pd.DataFrame] of OHLCV)
def feature_set_small(prices) -> dict[str, pd.DataFrame]   # 16 features
def feature_set_all(prices) -> dict[str, pd.DataFrame]     # 30 features

# Individual indicators
def momentum(close, window) -> pd.DataFrame
def volatility(close, window=20) -> pd.DataFrame
def rsi(close, window=14) -> pd.DataFrame
def ma_ratio(close, short=20, long=60) -> pd.DataFrame
def drawdown(close, window=60) -> pd.DataFrame
def dollar_volume_log(close, volume, window=20) -> pd.DataFrame
def hl_spread(high, low, close, window=20) -> pd.DataFrame

# Cross-sectional transforms
def cs_rank(df) -> pd.DataFrame   # per-row percentile rank
def cs_zscore(df) -> pd.DataFrame # per-row standardize
```

### `core/labels.py`

```python
LABEL_TYPES = ("raw", "excess", "zscore", "binned")

def build_labels(close, eras, horizon_days=5, label_type="excess", n_bins=5) -> pd.DataFrame
def forward_return(close, horizon_days=5) -> pd.DataFrame
def cross_sectional_excess(returns) -> pd.DataFrame
def per_era_zscore(returns, eras) -> pd.DataFrame
def per_era_binned(returns, eras, n_bins=5) -> pd.DataFrame
```

### `core/cv.py`

```python
def era_cv_splits(eras, n_splits=5, embargo=4, mode="expanding",
                  min_train_eras=52) -> list[tuple[list[int], list[int]]]
    """Returns list of (train_eras, val_eras) tuples."""

def build_oof_predictions(long_df, feature_cols, target_col, model_factory,
                          n_splits=5, embargo=4, mode="expanding",
                          min_train_eras=52, sample_weight_col=None,
                          verbose=True) -> pd.DataFrame
    """Adds 'oof_pred' and 'fold' columns. Returns modified DataFrame."""
```

### `core/model_factory.py`

```python
def build_model(model_type: str, model_params: dict) -> object
    """Construct a model. Raises ImportError for missing optional deps."""

def make_factory(model_type: str, model_params: dict) -> Callable[[], object]
    """Returns zero-arg factory. What cv.build_oof_predictions expects."""
```

### `core/metrics.py`

```python
def per_era_spearman(df, pred_col, target_col) -> pd.Series
def summary_stats(per_era_corr) -> dict   # {mean, std, sharpe, n_eras, win_rate, ...}
def cumulative_corr(per_era_corr) -> pd.Series
def max_drawdown(cum_corr) -> float

def custom_signal_contribution(df, pred_col, benchmark_col, target_col) -> pd.Series
    """CSC — BMC analog. Spearman(residual after orthogonalize vs benchmark, target)."""

def compute_results(df, pred_col="oof_pred", target_col="target",
                    benchmark_col=None, last_n_eras=200) -> dict
    """Build a complete result dict — JSON-serializable."""

def results_to_row(results: dict, label: str) -> dict
    """Flatten for comparison tables."""
```

### `core/pipeline.py`

```python
def run_experiment(cfg: dict, output_dir: Path | None = None) -> dict
    """Run a single config end-to-end. Writes predictions + results, returns results dict."""
```

### `core/experiment.py`

```python
def apply_variant(base_cfg: dict, variant: dict) -> dict
    """Apply dotted-path overrides. variant = {'model.params.learning_rate': 0.005}."""

def run_round(base_cfg, variants, output_dir, include_base=True) -> pd.DataFrame
    """Run base + all variants. Returns comparison DataFrame."""

def plateau_reached(round_summaries, primary_metric="csc_last_n_mean",
                    threshold=2e-4, n_required=2) -> bool
    """Numerai's stop rule."""
```

### `core/build_datasets.py`

```python
def build(version="v1", start="2016-01-01", end=None,
          universe_size=500, universe_size_downsample=200,
          era_downsample_factor=4, rebalance_freq="W-FRI",
          horizons=(5, 21)) -> None
    """Fetch FinLab US data + build features/labels/benchmark → write 3 parquets."""
```

---

## 6. Output Format

### `experiments/<round>/<config_name>/`

```
├── config_snapshot.json           ← JSON dump of the exact config used
├── predictions/
│   └── oof_predictions.parquet    ← columns: datetime, ticker, era, target, oof_pred, fold
├── results/
│   ├── results.json               ← full metrics
│   └── per_era.csv                ← columns: era, corr, benchmark_corr, csc, cum_corr
└── logs/                          ← reserved for future use
```

### `results.json` schema

```json
{
  "corr": {
    "mean": 0.0218, "std": 0.0421, "sharpe": 0.518,
    "min": -0.0823, "max": 0.0912, "n_eras": 312, "win_rate": 0.62
  },
  "corr_last_n": {
    "mean": 0.0231, "std": 0.0418, "sharpe": 0.553, ...
  },
  "max_drawdown": -0.0123,
  "cum_corr_final": 6.78,
  "benchmark_corr": { "mean": 0.0153, "sharpe": 0.387, ... },
  "avg_corr_with_benchmark": 0.4521,
  "csc": { "mean": 0.0094, "sharpe": 0.218, ... },
  "csc_last_n": { "mean": 0.0107, "sharpe": 0.265, ... },
  "last_n_eras": 100,
  "_meta": {
    "config_name": "lgbm_baseline_small",
    "n_features": 16, "n_eras": 312, "n_rows": 49832,
    "elapsed_sec": 47.2
  }
}
```

### `experiments/<round>/summary.csv` schema

```
name, error,
corr_mean, corr_std, corr_sharpe, corr_min, corr_max, corr_n_eras, corr_win_rate,
corr_last_n_mean, corr_last_n_sharpe, ...,
csc_mean, csc_sharpe, csc_last_n_mean, csc_last_n_sharpe,
max_drawdown, cum_corr_final, avg_corr_with_benchmark
```

---

## 7. Adding a New Model Type — Worked Example

加一個 `CatBoostRegressor`：

```python
# models/catboost_model.py
class CatBoostRegressorWrapper:
    def __init__(self, **params):
        from catboost import CatBoostRegressor
        defaults = dict(verbose=False, random_seed=1337, thread_count=-1)
        defaults.update(params)
        self.model = CatBoostRegressor(**defaults)

    def fit(self, X, y, sample_weight=None):
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model.predict(X)
```

```python
# core/model_factory.py — 加 entry
if model_type == "CatBoostRegressor":
    try:
        from models.catboost_model import CatBoostRegressorWrapper
    except ImportError as exc:
        raise ImportError(
            "catboost is required. Install with `pip install catboost`."
        ) from exc
    return CatBoostRegressorWrapper(**model_params)
```

```python
# baselines/lgbm_catboost_compare.py — 加 config
CONFIG = {
    "data": {...},  # 同 baseline 一樣
    "model": {
        "type": "CatBoostRegressor",
        "benchmark_col": "momentum_126d",
        "params": {
            "iterations": 500,
            "learning_rate": 0.03,
            "depth": 6,
            "l2_leaf_reg": 5.0,
        },
    },
    ...
}
```

```bash
# Smoke test
PYTHONPATH=. python -m core.cli --config baselines/lgbm_catboost_compare.py
# Expected: corr_mean ∈ [0.005, 0.04]. 唔係嘅話 features / target alignment 出問題。
```

---

## 8. Adding a New Feature Set — Worked Example

```python
# core/features.py — 加 function
def feature_set_fundamentals(prices):
    """Combine technicals + simple fundamentals from FinLab."""
    feats = feature_set_all(prices)

    # 假設你喺 build_datasets 度已經 attach 咗 quarterly fundamentals
    # 呢度 demo 一個 simple TTM-EPS factor:
    from finlab import data
    data.set_market("us")
    eps = data.get("us_income_statement:eps_diluted")
    close = prices["close"]
    pe_ttm = close / eps.rolling(4).sum()
    feats["pe_ttm"] = pe_ttm
    feats["pe_ttm_rank"] = cs_rank(pe_ttm)
    feats["log_pe_ttm"] = pe_ttm.where(pe_ttm > 0).apply(np.log)
    return feats

FEATURE_SETS["fundamentals"] = feature_set_fundamentals
```

Update `build_datasets.py` 嚟 include 個新 feature set 落 parquet，然後 config 用 `feature_set="fundamentals"`。

---

## 9. Common Errors + Fixes

| Error                                                            | Cause                                              | Fix                                          |
|------------------------------------------------------------------|----------------------------------------------------|----------------------------------------------|
| `FileNotFoundError: data/v1/full.parquet`                        | 冇 run build_datasets                              | `python -m core.build_datasets`              |
| `ValueError: model.params must be specified`                     | Config 冇 `model.params` key                       | 加埋 explicit params dict                    |
| `ValueError: n_splits=5 > number of unique eras=3`               | Downsample 太狠或者 date range 太細                | 增加 `extra_era_downsample` 或者放寬 dates   |
| `ImportError: xgboost is required for XGBRegressor`              | 用 XGBRegressor 但冇 install xgboost               | `pip install xgboost`                        |
| `ZoneInfoNotFoundError: 'No time zone found with key US/Eastern'`| Container 缺 tzdata                                | `pip install tzdata`                         |
| Per-era corr 全部 NaN                                            | Target column 全 NaN — 通常係 horizon 喺 date 末尾 | 縮短 `end_date` 或者 check label generation |
| `corr_mean = 0.85` 個 model 勁好                                 | Lookahead bias                                     | Check 你嘅 feature window 同 target horizon 有冇 overlap |

---

## 10. Dependencies

```
# Required
finlab>=2.0.12        # data
pandas>=2.0
numpy>=1.24
scipy>=1.11
scikit-learn>=1.3
lightgbm>=4.0
pyarrow               # parquet I/O

# Optional
xgboost               # for XGBRegressor model type
catboost              # for CatBoostRegressor (custom)
matplotlib            # for analysis compare plot
tzdata                # for US/Eastern timezone in containers

# Recommended for AI agent integration
codex-cli or claude-code or opencode
```

---

## 下篇預告

**第 5 篇 — Practical Walkthrough**：完整用真實 FinLab data 跑 4 round research，每 round 真實 numbers + table + plot，最後 deploy 落 FinLab `sim()` 做 transaction-cost-aware backtest 同 stake decision。
