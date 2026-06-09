# 第 1 篇：架構同設計哲學 — 點解要 Port Numerai Framework 落 FinLab

> Series: *FinLab Agentic ML for US Stocks*
> 1 / 5 — Architecture & Philosophy

---

## TL;DR

呢個 series 講解點樣將 `numerai/example-scripts` 嘅 **agentic research framework** 移植落 **FinLab US equity data**，整出一套可以由 AI agent（或者你自己）持續做 ML model research、CV 評估、同 deployment 嘅 toolkit。

本篇先講 **點解** 要咁做、五個核心設計決策、以及成個 framework 嘅 high-level shape。後面四篇深入 code。

---

## 1. 動機：FinLab + Numerai 互補在邊

| 你想要乜                                          | FinLab 提供 | Numerai framework 提供                                              |
| ------------------------------------------------- | ----------- | ------------------------------------------------------------------- |
| 高 quality、survivorship-free 嘅 US OHLCV         | ✅          |                                                                     |
| 真實 fundamentals (filing-date aligned quarterly) | ✅          |                                                                     |
| Backtest engine + transaction costs               | ✅          |                                                                     |
| Config-driven experiment pipeline                 |             | ✅                                                                  |
| 標準化 era-based CV w/ embargo                    |             | ✅                                                                  |
| **BMC (signal contribution vs benchmark)** metric |             | ✅                                                                  |
| Scout → Scale + plateau detection 嘅實驗紀律      |             | ✅                                                                  |
| AI agent 可以 self-drive 嘅 skill format          |             | ✅                                                                  |

FinLab 強在 **data layer + backtest**，弱在 **ML experiment discipline**。Numerai framework 啱啱相反 — 佢有最 mature 嘅 quant ML experiment loop，但 data 係 anonymized obfuscated features，你冇辦法 inject 真實 fundamentals 或者用佢 train 一個 deployable 嘅 US stock strategy。

**Port over 之後**，你得到一個 single workflow：

```
FinLab raw data  →  features.py  →  long-format parquet  →  pipeline.py  →  CV + CSC
                                                                    ↓
                                                            experiment.py rounds
                                                                    ↓
                                              winner config → 落 FinLab sim() / live trading
```

---

## 2. 五個核心設計決策

### 2.1 Config-driven，唔好 hardcode

Numerai 嘅每個 experiment 就係一個 **Python dict file**。冇 argparse hell、冇 magic kwargs、冇散落各處嘅 hyperparameters。一個 config 講晒：data version、universe、feature set、model type、model params、CV settings、output path。

點解 work：
- **Reproducible** — config snapshot 跟住 results 一齊寫低，你可以三個月後再 re-run。
- **Diffable** — `git diff baselines/A.py baselines/B.py` 一眼睇到變咗咩。
- **Sweepable** — `experiment.apply_variant(base, {"model.params.learning_rate": 0.005})` 就係 dotted-path override。

### 2.2 Pipeline 同 model 嚴格隔離

`core/pipeline.py` 永遠唔會 import LightGBM、XGBoost、PyTorch。佢只識：
- Load parquet
- 用 `model_factory.build_model(type, params)` 拎個 sklearn-style estimator
- 餵 `(X_train, y_train)` 入去
- 收 `predict(X_val)` 出嚟
- 算 metrics

新 model 永遠 lives 喺 `models/*.py` 加埋一個 `model_factory.py` 嘅 registry entry。完全唔需要 touch pipeline。

```python
# core/model_factory.py
if model_type == "XGBRegressor":
    try:
        from models.xgb import XGBRegressorWrapper
    except ImportError as exc:
        raise ImportError("xgboost is required for XGBRegressor.") from exc
    return XGBRegressorWrapper(**model_params)
```

**Lazy import** 嘅好處：你冇 install xgboost 都 import 得到 framework，行得到 LightGBM experiments，只係 XGB config 會 fail。

### 2.3 Era-based CV with embargo

Random K-fold 喺 time series 上面係 **leakage 嘅源頭**。Numerai 用 era（每週 / 每月一個 bucket）做 CV split unit，並且 **embargo** 開 train 同 val 之間 N 個 eras，防止 forward-return overlap 嘅 lookahead。

我哋直接 port：
- 每個 rebalance period（default `W-FRI`）= 一個 era
- `mode="expanding"`：train uses all eras before val_start - embargo
- `mode="blocked"`：train uses eras outside `[val_start - embargo, val_end + embargo]`
- `embargo = horizon / period`（5-day forward return + weekly rebalance → embargo ≥ 1，安全起見用 4）

呢個係 **比 sklearn `TimeSeriesSplit` 更嚴格** 嘅實作。

### 2.4 CSC：BMC 嘅 FinLab 版本

Numerai 嘅 **BMC (Benchmark Model Contribution)** 量度你個 model 對比 official benchmark (`v52_lgbm_ender20`) 有幾多 unique signal。簡化講：

```
beta       = Cov(your_pred, benchmark_pred) / Var(benchmark_pred)
residual   = your_pred - beta * benchmark_pred
BMC_era    = Spearman(residual, target) per era
```

**呢個係 quant trading 嘅核心問題之一**：你個 model 係咪只係複製咗已知 factor？定有冇加 value？

我哋叫呢個 metric 做 **CSC (Custom Signal Contribution)**，default benchmark 用 126-day momentum 嘅 cross-sectional rank — 一個 free、deterministic、跟住數據 ship 嘅 baseline。你可以換做你自己嘅 production model output。

CSC > 0 → 你個 model 有 benchmark 之外嘅 signal
CSC ≈ 0 → 純粹複製 benchmark
CSC < 0 → 比 benchmark 嘅 inverse 更差，可能 overfitting

### 2.5 Scout → Scale + Plateau detection

**Scout phase**：
- Downsampled parquet（每 4 個 era 抽一個 + universe top-200 instead of top-500）
- Small feature set
- ~30 sec per config
- 行 4–5 個 single-variable variants per round

**Scale phase**：
- Full parquet, feature set "all"
- ~5–15 min per config
- 只 run scout-phase 嘅 winners

**Plateau detection**：

```python
def plateau_reached(round_summaries, threshold=2e-4, n_required=2):
    """連續 n_required 個 round 都冇 beat 之前最好成績超過 threshold → stop."""
```

呢個係 **防止過度 sweep** 嘅紀律。冇個自動 stop 條件，你會無限 tune 落去 → overfit 到 CV 上面但 OOS 一樣冧。

---

## 3. 文件 Layout

```
/opt/data/finlab-agentic/
├── README.md
├── core/
│   ├── constants.py          # paths, defaults
│   ├── config.py             # CONFIG dict loader + validator
│   ├── data.py               # universe construction, wide→long, parquet I/O
│   ├── features.py           # technicals + cross-sectional transforms
│   ├── labels.py             # forward return + excess/zscore/binned variants
│   ├── cv.py                 # era-based CV + OOF builder
│   ├── model_factory.py      # registry: model_type → wrapper
│   ├── metrics.py            # corr, CSC, drawdown, summary
│   ├── pipeline.py           # train + score one config
│   ├── experiment.py         # round runner + plateau detector
│   ├── analysis.py           # CLI: show / compare / plot
│   ├── build_datasets.py     # one-time FinLab fetch → parquet
│   └── cli.py                # `python -m core.cli --config ...`
├── models/
│   ├── lgbm.py               # LightGBM wrapper
│   ├── xgb.py                # XGBoost (lazy import)
│   ├── ridge.py              # sklearn Ridge baseline
│   └── ensemble.py           # weighted average of sub-models
├── baselines/
│   ├── lgbm_baseline_small.py
│   └── lgbm_baseline_deep.py
├── experiments/              # output dir (gitignored)
└── articles/                 # this series
```

呢個 mirror 咗 Numerai 嘅 `numerai/agents/code/...` layout，只係細個一啲、focused on US single-name equities。

---

## 4. End-to-End Flow

```
       ┌──────────────────────────────────────────────────┐
       │ build_datasets.py  (run once, ~5-15 min)         │
       │   FinLab us_price:* → universe mask → features   │
       │   + labels + benchmark → data/v1/*.parquet       │
       └────────────────────────┬─────────────────────────┘
                                │
        ┌───────────────────────┴──────────────────────┐
        │                                              │
        ▼                                              ▼
   ┌─────────────────┐                          ┌────────────────────┐
   │ cli.py          │                          │ experiment.py      │
   │ run ONE config  │                          │ run a ROUND of     │
   │ → results.json  │                          │ N variants         │
   │ → per_era.csv   │                          │ → summary.csv      │
   └────────┬────────┘                          │ → plateau check    │
            │                                   └──────────┬─────────┘
            ▼                                              │
   ┌─────────────────────────────────────────────────────────┐
   │ analysis.py show / compare → cum_corr plot, table       │
   └─────────────────────────────────────────────────────────┘
                                │
                                ▼
        ┌─────────────────────────────────────────┐
        │ Winner → FinLab sim() backtest with     │
        │ transaction costs → optional live trade │
        └─────────────────────────────────────────┘
```

---

## 5. 同 Vanilla FinLab ML Workflow 嘅分別

FinLab 嘅 `finlab.ml` module 提供：`feature.combine()` + `label.excess_over_mean()` + 你自己 train/predict + `sim()`。功能齊但 **冇 experiment discipline**。你會發現自己：

- 改個 hyperparameter，覆寫 notebook cell，舊結果消失
- 冇 systematic 嘅 CV with embargo（`TimeSeriesSplit` 唔 handle 多週 forward return overlap）
- 冇 BMC / signal contribution 概念，只有 raw IC 同 Sharpe
- 改個 feature set 時手動拎 file，唔知 30 個 experiment 邊個用咗咩 config

呢個 framework 強制咗 **每個 experiment 都有：snapshot config、versioned output dir、可以 diff 嘅 result table、可以 replay 嘅 parquet**。對於 long-term research，呢啲 discipline overhead 賺多倍返。

---

## 6. 下篇預告

**第 2 篇 — Core Pipeline Deep-Dive**

下篇講 `core/pipeline.py` 點 orchestrate 一個 single config run、`build_datasets.py` 點樣處理 universe construction + lookahead bias prevention、以及 era CV 嘅 expanding/blocked mode 點揀。會貼完整可 reproduce 嘅 code。
