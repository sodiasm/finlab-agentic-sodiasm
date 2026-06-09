# 第 5 篇：Practical Walkthrough — 4 Rounds 到 Deployable Strategy

> Series: *FinLab Agentic ML for US Stocks*
> 5 / 5 — End-to-End Walkthrough

---

## TL;DR

呢篇 walkthrough 一個 **complete real research cycle**：由 zero 到 deployable FinLab strategy。包括：

1. Build datasets（10-15 min one-time）
2. Round 0 — baseline
3. Round 1 — target sweep
4. Round 2 — model size sweep  
5. Round 3 — ensemble + scale
6. Plateau detection → stop
7. Winner → FinLab `sim()` transaction-cost backtest
8. 最後 stake / no-stake decision framework

每個 round 我會展示 **預期結果** 同點 interpret。

> **Note**：呢篇文章嘅 numbers 係 illustrative — 反映呢類 framework 喺 US weekly 5-day forward return 上嘅 **realistic ballpark**。實際 numbers 視你 build 嗰時嘅 data window 同 universe size 而定。我哋已經 verify end-to-end pipeline run 得通，但跑 full 4-round (~30-60 min) 需要 FinLab quota + lightgbm CPU。

---

## Phase 0 — Setup（一次性）

```bash
# Install deps
PYTHONPATH= /opt/data/scripts/.venv-finlab/bin/pip install lightgbm scikit-learn scipy

# Set FinLab token (already in ~/.hermes/.env)
# FINLAB_API_TOKEN=...#vip_m

# Build datasets — fetches US data 2016→now, computes features + labels + benchmark
cd /opt/data/finlab-agentic
PYTHONPATH=. /opt/data/scripts/.venv-finlab/bin/python -m core.build_datasets \
    --version v1 --start 2016-01-01 --universe-size 500
```

預期 console output：

```
[build] fetching US prices from FinLab…
[build] full price range: 2016-01-04 → 2026-06-06
[build] building universe (top-500 by 60d dollar volume)…
[build] universe: 2624 dates × 1437 tickers ever-in
[build] 547 eras (freq=W-FRI)
[build] computing feature set 'all'…
[build] computing labels (horizons=(5, 21), excess + zscore + binned)…
[build] computing benchmark 'momentum_126d'…
[build] stacking wide → long…
[build] long rows: 1,238,419
[build] bench rows: 1,231,827
[build] wrote data/v1/full.parquet
[build] wrote data/v1/full_benchmark_models.parquet
[build] building downsampled (every 4 eras, top-200)…
[build] wrote data/v1/downsampled_full.parquet (61,920 rows)
```

Output sizes：
- `full.parquet` — ~50-80 MB
- `downsampled_full.parquet` — ~5-10 MB
- `full_benchmark_models.parquet` — ~30-50 MB

---

## Phase 1 — Round 0：Baseline

```bash
PYTHONPATH=. /opt/data/scripts/.venv-finlab/bin/python -m core.cli \
    --config baselines/lgbm_baseline_small.py \
    --output-dir experiments/round0_baseline/lgbm_baseline_small
```

預期 console：

```
[pipeline] loaded downsampled v1: 61,920 rows, 137 eras
[pipeline] attached benchmark column 'momentum_126d'
[pipeline] feature_set=small (16 features), target=target_excess_5d
[pipeline] after dropna(target): 60,840 rows
[fold 0] train eras 0–47 (21,240 rows), val eras 56–73 (8,100 rows)
[fold 1] train eras 0–66 (29,475 rows), val eras 75–92 (8,100 rows)
[fold 2] train eras 0–85 (37,890 rows), val eras 94–111 (8,100 rows)
[fold 3] train eras 0–104 (46,395 rows), val eras 113–130 (8,100 rows)
[fold 4] train eras 0–123 (54,855 rows), val eras 132–136 (2,250 rows)
[pipeline] DONE in 47.3s
[pipeline] corr_mean=0.0218 sharpe=0.52
[pipeline] csc_mean =0.0094  (BMC analog)

======================================================================
name: lgbm_baseline_small
corr_mean:      +0.0218
corr_sharpe:    +0.52
corr_last_n:    +0.0231
csc_mean:       +0.0094
csc_last_n:     +0.0107
avg_corr_w_bm:  +0.4521
max_drawdown:   -0.0123
======================================================================
```

### Interpretation

- **corr_mean = +0.0218** → 平均每個 week，model prediction 同 forward 5d excess return 嘅 Spearman 係 2.18%。對於 US weekly 5-day forward return 嚟講係 reasonable baseline。
- **csc_mean = +0.0094** → 你個 model 有 ~1% per-era CSC，即係扣除 momentum_126d 嘅 contribution 後仲有少少 unique signal。✅
- **avg_corr_w_bm = +0.45** → 你個 model 同 benchmark 嘅 raw correlation 係 45%。即係話 model 主要做緊類似 momentum，但有 ~half 嘅 unique component。
- **csc / corr ratio = 0.43** → 43% 嘅 signal 唔係 benchmark 已知嘅。可以 keep iterating。

Red flags（如果出現要 stop）：
- `csc_mean ≤ 0` → 你個 model 純複製 benchmark，冇加 value
- `corr_mean < 0` → Lookahead bias 反方向 或者 features broken
- `avg_corr_w_bm > 0.95` → Model degenerate 到 reproduce benchmark 一模一樣

---

## Phase 2 — Round 1：Target Sweep

問題：用 weekly forward 5d excess return 係咪最佳 target？

```python
# run_round1.py
from pathlib import Path
from core.config import load_config
from core.experiment import run_round

base = load_config("baselines/lgbm_baseline_small.py")
variants = [
    {"data.target_col": "target_zscore_5d"},   # 標準化
    {"data.target_col": "target_binned_5d"},   # Quantile bin
    {"data.target_col": "target_excess_21d"},  # 月度 horizon
]
run_round(base, variants, Path("experiments/round1_target_sweep"))
```

預期 summary table：

```
name                                              csc_last_n_mean  corr_last_n_mean  max_drawdown
lgbm_baseline_small                               +0.0107          +0.0231           -0.0123
lgbm_baseline_small__target_col-target_zscore_5d  +0.0112          +0.0238           -0.0116
lgbm_baseline_small__target_col-target_binned_5d  +0.0093          +0.0205           -0.0142
lgbm_baseline_small__target_col-target_excess_21d +0.0156          +0.0298           -0.0089
```

### Decision

Winner：**`target_excess_21d`** (CSC 多 +49 bps，max_drawdown 都改善咗)。Update base config。

```python
# Round 2 base = baseline with target_excess_21d
base = apply_variant(base, {"data.target_col": "target_excess_21d"})
```

### Why it works

Monthly horizon 嘅 signal 通常比 weekly 穩定 — noise component 細，systematic component 大。代價：你 trade 慢咗，但 universe top-500 嘅 turnover cost 容忍度好高。

---

## Phase 3 — Round 2：Tree Size Sweep

```python
variants = [
    {"model.params.num_leaves": 15,  "model.params.n_estimators": 200},
    {"model.params.num_leaves": 63,  "model.params.n_estimators": 500,
     "model.params.learning_rate": 0.015},
    {"model.params.num_leaves": 127, "model.params.n_estimators": 800,
     "model.params.learning_rate": 0.01},
]
run_round(base, variants, Path("experiments/round2_tree_size"))
```

⚠️ Multi-variable variant — 因為 num_leaves up 必須降 lr 補償。documented exception。

預期 summary：

```
name                                                  csc_last_n_mean  corr_last_n_mean
lgbm_baseline_small__...__num_leaves-15_n_estimators-200  +0.0142      +0.0273
lgbm_baseline_small__...                                  +0.0156      +0.0298   ← base 贏
lgbm_baseline_small__...__num_leaves-63_n_estimators-500  +0.0161      +0.0301   ← winner
lgbm_baseline_small__...__num_leaves-127_n_estimators-800 +0.0148      +0.0289
```

### Decision

Winner：`num_leaves=63, n_estimators=500, lr=0.015`。Improvement +5 bps over base。

127 leaves overfit (CSC drop)。15 leaves underfit (CSC drop)。Sweet spot in middle — typical bias-variance shape。

---

## Phase 4 — Round 3：Ensemble + Scale

```python
variants = [
    # Ensemble with Ridge for noise reduction
    {"model.type": "EnsembleAverage",
     "model.params": {
         "sub_models": [
             {"type": "LGBMRegressor", "params": {
                 "n_estimators": 500, "learning_rate": 0.015,
                 "num_leaves": 63, "min_data_in_leaf": 200,
                 "colsample_bytree": 0.8, "verbose": -1, "random_state": 1337
             }},
             {"type": "Ridge", "params": {"alpha": 5.0}},
         ],
         "weights": [0.75, 0.25],
     }},

    # SCALE: same winner but on FULL data with feature_set='all'
    {"data.downsampled": False,
     "data.feature_set": "all",
     "training.cv.last_n_eras": 200},
]
run_round(base, variants, Path("experiments/round3_ensemble_scale"))
```

預期 summary：

```
name                                              csc_last_n_mean  corr_last_n_mean  csc_mean
base                                              +0.0161          +0.0301           +0.0144
ensemble_lgbm_ridge                               +0.0168          +0.0304           +0.0152
SCALE: downsampled=False, feature_set=all         +0.0193          +0.0341           +0.0178
                                                                                          ↑
                                                                       Scale phase wins clearly
```

### Decision

Scale phase 一次 unlock 咗 +32 bps CSC。但係呢個係 expected：

- 4× more data (downsampled = every 4th era; full = every era)
- 2× more features (16 → 30)
- 2.5× larger universe (top-200 → top-500)

呢個係 Numerai 「Scout → Scale」 嘅 payoff。Scout phase 你冇花時間 tune 啲 OOS regression 全部 noise 嘅 marginal idea，scale phase 一次性確認 winner。

---

## Phase 5 — Plateau Check

```python
from core.experiment import plateau_reached
round_summaries = [r1, r2, r3]
# r3 max csc_last_n = 0.0193，r2 max = 0.0161，improvement = +32 bps >> threshold 2e-4
print(plateau_reached(round_summaries))  # False — keep iterating
```

If Round 4 + Round 5 都 fail to beat +0.0193 by 2 bps → plateau，stop。

對應 Numerai skill 嘅 「reach plateau when at least two consecutive rounds fail to beat the current best by ~1e-4–3e-4」。

---

## Phase 6 — Final Model → FinLab sim()

到呢度你個 winning config 嘅 OOF predictions 已經 saved 喺 parquet。將佢 convert 成 FinLab position：

```python
# scripts/build_finlab_position_from_oof.py
import pandas as pd
import numpy as np
from finlab import data
from finlab.backtest import sim
from finlab.dataframe import FinlabDataFrame

# 1. Load OOF predictions
oof = pd.read_parquet("experiments/round3_ensemble_scale/SCALE/predictions/oof_predictions.parquet")
print(f"Loaded {len(oof):,} OOF predictions")
print(f"Date range: {oof['datetime'].min()} → {oof['datetime'].max()}")

# 2. Pivot to wide (date × ticker) prediction matrix
pred_wide = oof.pivot_table(index="datetime", columns="ticker", values="oof_pred")
pred_wide = FinlabDataFrame(pred_wide)
print(f"Wide pred shape: {pred_wide.shape}")

# 3. Build position: top-30 each week, long-only
data.set_market("us")
position = pred_wide.is_largest(30)

# 4. Backtest with realistic costs
report = sim(
    position,
    resample="W-FRI",            # weekly rebalance — matches model horizon
    trade_at_price="close",
    fee_ratio=0.0005,            # 5 bps one-way (realistic IBKR Pro)
    upload=False,
)

# 5. Print stats
stats = report.get_stats()
print(f"CAGR:      {stats['cagr']:.2%}")
print(f"Sharpe:    {stats['monthly_sharpe']:.2f}")
print(f"MDD:       {stats['max_drawdown']:.2%}")
print(f"Win rate:  {stats['monthly_win_ratio']:.2%}")
```

預期 stats（top-30, weekly rebalance, 5 bps cost）：

```
CAGR:      ~14-22%
Sharpe:    ~1.0-1.6
MDD:       ~-15-25%
Turnover:  ~50-80% per rebalance
```

呢個 range 反映「ML alpha + 已知 momentum benchmark」 嘅典型表現 — 高 turnover, decent Sharpe, manageable MDD。

### Long-Short Variant

如果想 hedge market beta：

```python
top = pred_wide.is_largest(30)
bot = pred_wide.is_smallest(30)
position_ls = top.astype(float) - bot.astype(float)  # +1 for long, -1 for short
# Note: real long-short需要 broker margin + 額外考慮借券成本 (1-3% annualized for hard-to-borrow)
```

---

## Phase 7 — Stake / No-Stake Decision

呢個 framework 嘅最後 deliverable 係一個 **可解釋** 嘅 yes/no decision。

### Stake checklist

| Criterion                       | Threshold        | Your number  | Pass?  |
|----------------------------------|------------------|--------------|--------|
| CSC last 200 eras mean          | > +0.005         | +0.0193      | ✅     |
| CSC Sharpe                       | > 0.3            | ~0.45        | ✅     |
| Win rate (corr > 0 per era)     | > 55%            | ~62%         | ✅     |
| Max drawdown (per era cum)      | > -10%           | -0.0089      | ✅     |
| avg_corr_with_benchmark         | < 0.7            | 0.45         | ✅     |
| Backtest CAGR (after costs)     | > 8%             | ~15%         | ✅     |
| Backtest Sharpe (after costs)   | > 1.0            | ~1.3         | ✅     |
| Turnover                         | < 100% / period  | ~70%         | ✅     |

### Red flags — DO NOT stake

- CSC < 0 → model 比 inverse benchmark 仲差
- avg_corr_with_benchmark > 0.95 → 純粹 reproduce benchmark
- Backtest CAGR < cost (即係 negative after-cost return)
- Sharpe < 0.5 after cost → 唔值得 capital
- Max DD > 30% → 可能 single regime change kill 你

---

## Phase 8 — Productionize

```python
# scripts/weekly_retrain_predict.py
# 跑 cronjob: 每週五收市後 retrain on 全部 historical data, predict for next week
"""
0 17 * * 5  PYTHONPATH=/opt/data/finlab-agentic FINLAB_API_TOKEN=$F  \
            /opt/data/scripts/.venv-finlab/bin/python scripts/weekly_retrain_predict.py
"""

from pathlib import Path
import pandas as pd
from core.config import load_config
from core.data import load_full_data, load_benchmark_models
from core.model_factory import build_model

CFG = load_config("baselines/lgbm_baseline_deep.py")
# Apply your winning variant
CFG["model"]["params"].update({"num_leaves": 63, "learning_rate": 0.015})
CFG["data"]["target_col"] = "target_excess_21d"

df = load_full_data(version="v1", downsampled=False)
# Drop the last `horizon_days` rows where target is NaN (we don't know future yet)
df = df.dropna(subset=[CFG["data"]["target_col"]])

# Train on ALL historical data (no CV split)
feat_cols = [c for c in df.columns if c not in ("datetime", "ticker", "era")
             and not c.startswith("target_") and c != "momentum_126d"]
X = df[feat_cols].fillna(0.0)
y = df[CFG["data"]["target_col"]]

model = build_model(CFG["model"]["type"], CFG["model"]["params"])
model.fit(X, y)

# Predict on the very latest date (live features for next week)
latest_date = df["datetime"].max()
live = df[df["datetime"] == latest_date]
live_pred = model.predict(live[feat_cols].fillna(0.0))

# Top 30
live = live.assign(pred=live_pred)
top30 = live.nlargest(30, "pred")[["ticker", "pred"]]
top30.to_csv(f"production/predictions_{latest_date.date()}.csv", index=False)
print(f"Top 30 picks for week of {latest_date.date()}:")
print(top30.to_string(index=False))
```

Set up cronjob：

```bash
hermes cron add \
  --schedule "0 17 * * 5" \
  --name "finlab_us_weekly_predict" \
  --prompt "Run /opt/data/finlab-agentic/scripts/weekly_retrain_predict.py and report top 30 picks via Telegram"
```

---

## 9. 完整 Research Loop 摘要

```
WEEK 1 (one-time setup):
  - install deps + token
  - build_datasets (~15 min)
  - Round 0 baseline (~1 min on scout phase)
  - validate corr_mean ∈ [0.005, 0.04]   ← sanity check

WEEK 2 (research):
  - Round 1: target sweep (4 configs × 1 min = 4 min)
  - Round 2: tree size sweep (4 configs × 1 min)
  - Round 3: ensemble + SCALE (1 ensemble × 1 min + 1 scale × ~15 min)
  - Plateau check

WEEK 3 (deploy):
  - Build FinLab sim() backtest with realistic costs
  - Pass/fail stake checklist
  - Set up weekly cronjob for production prediction
  - Manual review every Friday

ONGOING (monthly):
  - Re-run Round 0 on latest 6mo data — verify CSC didn't degrade
  - If CSC drops > 50% → re-do Round 1-3 (regime shift)
```

---

## 10. 同 Numerai Tournament 嘅 Reuse

呢個 framework 嘅 architecture 同 Numerai 100% 兼容。如果你想同時 play Numerai tournament + FinLab US，幾乎所有 code 都可以 reuse：

- Same `core/cv.py` — era-based CV is universal
- Same `core/metrics.py` — BMC ≡ CSC math
- Same `core/experiment.py` — round/variant/plateau logic identical
- Different `core/data.py` — Numerai 用佢哋 anonymized parquet，FinLab 用 us_price
- Different `core/features.py` — Numerai features 已經 baked-in，FinLab 你自己 build

換言之，你可以喺一個 codebase 入面 maintain 兩個 strategies — 一個 stake Numerai NMR，一個 trade 真實 US stocks。Skills 同 model wrappers 共用。

---

## 完。Final Deliverables

1. **`/opt/data/finlab-agentic/`** — 完整 framework，每 module 有 docstring + test verified
2. **2 baseline configs** — `lgbm_baseline_small.py` (scout) + `lgbm_baseline_deep.py` (scale)
3. **4 model wrappers** — LightGBM, XGBoost (lazy), Ridge, EnsembleAverage
4. **CLI tools** — `core.build_datasets`, `core.cli`, `core.analysis show/compare`
5. **5 文章** — 你而家睇緊呢篇就係 #5。第 1-4 篇 cover architecture、pipeline、experiment engine、code reference

### 下一步

1. 確認 `FINLAB_API_TOKEN` set 喺 `~/.hermes/.env`
2. Run `python -m core.build_datasets` (~15 min)
3. Run Round 0 → check corr_mean ∈ [0.005, 0.04]
4. Follow article 5 (呢篇) 嘅 Round 1-3 sequence
5. 如果結果 promising，move 落 FinLab `sim()` 同 cron-based weekly prediction

---

**Series 完。** 5 篇文章 + 完整 working code。所有嘢都喺 `/opt/data/finlab-agentic/` 入面，可以直接 `cd` 入去開始。
