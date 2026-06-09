# 第 3 篇：Experiment Engine — Rounds、Variants、Plateau Detection

> Series: *FinLab Agentic ML for US Stocks*
> 3 / 5 — Experiment Engine

---

## TL;DR

呢篇講 `core/experiment.py` — Numerai framework 嘅 secret sauce。佢將 ML model research 由 「亂咁試 hyperparameter」 升級做 **structured rounds of single-variable variants with plateau detection**。

你會 learn 到：

- 一個 round = base config + 4-5 個 single-variable variants
- `apply_variant()` 嘅 dotted-path override 點 work
- Plateau detection 點樣 prevent overfit-by-tuning
- 經典 sweep dimensions：target, model, feature set, learning rate
- 點樣 chain rounds — 一個 round 嘅 winner 變下個 round 嘅 base

---

## 1. Mental Model：Round-based vs Random Search

### Random search（你 most-likely 而家做緊嘅）

```python
# 「俾我跑 100 個 hyperparameter combinations 等我撈最好嗰個」
from sklearn.model_selection import RandomizedSearchCV
search = RandomizedSearchCV(model, param_distributions, n_iter=100, cv=tscv)
search.fit(X, y)
```

問題：
- **冇 narrative** — 你冇辦法解釋點解 winner 係 winner
- **Multiple comparisons** — 100 次試，至少 5% 純運氣 「好成績」
- **唔知幾時 stop** — 試到 100 個冇 plateau detection，繼續試到 1000 都試到
- **冇 baseline awareness** — 你不知 winner 有冇 beat 一個 trivial benchmark

### Round-based（Numerai approach）

```
ROUND 0: BASELINE
  └─ baseline_lgbm_small (the reference)

ROUND 1: TARGET SWEEP
  └─ base + target=target_zscore_5d
  └─ base + target=target_binned_5d
  └─ base + target=target_excess_21d  ← winner

ROUND 2: LEARNING RATE x N_ESTIMATORS SWEEP (anchored on round 1 winner)
  └─ winner + lr=0.005, n_est=600
  └─ winner + lr=0.01,  n_est=300
  └─ winner + lr=0.02,  n_est=200      ← new winner
  └─ winner + lr=0.05,  n_est=100

ROUND 3: FEATURE SET SCALE
  └─ winner + feature_set=all, downsampled=False  ← scale phase
  └─ winner + feature_set=all + ridge_baseline    ← sanity check

ROUND 4: PLATEAU CHECK — no improvement >2e-4 over R3 → STOP
```

每 round 變 **一個 variable**。每 round 後 update baseline 做最佳 variant。Plateau 時 stop。

---

## 2. `apply_variant()` — dotted-path config override

```python
# core/experiment.py
def apply_variant(base_cfg: dict, variant: dict) -> dict:
    """variant 用 dot-paths 例如 'model.params.learning_rate'."""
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
```

Usage：

```python
from core.config import load_config
from core.experiment import apply_variant

base = load_config("baselines/lgbm_baseline_small.py")

# Single-variable variant
v1 = apply_variant(base, {"model.params.learning_rate": 0.005})
print(v1["_meta"]["config_name"])
# → lgbm_baseline_small__learning_rate-0005

# Multi-key variant（用 sparingly — 違反 single-variable principle）
v2 = apply_variant(base, {
    "model.params.learning_rate": 0.005,
    "model.params.n_estimators": 600,
})
```

呢個 mechanism 嘅好處：
- **冇 deep copy bug** — `deepcopy` 確保 base 唔會被污染
- **Auto-naming** — output directory 名 reflect 咗 variant，唔使手動 label
- **Diffable** — 兩個 config snapshot 直接 `diff` 就 see 到變咗咩

---

## 3. `run_round()` — 跑成 round 自動 summary

```python
# core/experiment.py
def run_round(base_cfg, variants, output_dir, include_base=True):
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
    df.to_csv(output_dir / "summary.csv", index=False)
    print(df.to_string(index=False))
    return df
```

每個 round 後嘅 output：

```
experiments/round1_target_sweep/
├── lgbm_baseline_small/                   ← base
│   ├── config_snapshot.json
│   ├── results/results.json
│   ├── results/per_era.csv
│   └── predictions/oof_predictions.parquet
├── lgbm_baseline_small__target_col-target_z/  ← variant 1
│   └── ...
├── lgbm_baseline_small__target_col-target_b/  ← variant 2
│   └── ...
└── summary.csv                            ← comparison table
```

`summary.csv` 樣：

```
name                                              corr_mean  csc_mean  csc_last_n_mean  max_drawdown
lgbm_baseline_small                               +0.0218    +0.0094   +0.0107          -0.0123
lgbm_baseline_small__target_col-target_z          +0.0231    +0.0103   +0.0118          -0.0118
lgbm_baseline_small__target_col-target_b          +0.0205    +0.0091   +0.0095          -0.0135
lgbm_baseline_small__target_col-target_excess21  +0.0289    +0.0151   +0.0172          -0.0094
```

Winner： `target_excess_21d`。下個 round 嘅 base 就用呢個 variant 出嚟嘅 config。

---

## 4. Plateau Detection — 點知幾時 stop

```python
# core/experiment.py
def plateau_reached(round_summaries, primary_metric="csc_last_n_mean",
                    threshold=2e-4, n_required=2):
    """連續 n_required 個 round 都冇 beat 之前最好成績超過 threshold → plateau."""
    if len(round_summaries) < n_required + 1:
        return False
    earlier = round_summaries[:-n_required]
    recent = round_summaries[-n_required:]
    best_earlier = max(df[primary_metric].max() for df in earlier
                       if primary_metric in df.columns and not df.empty)
    return all((df[primary_metric].max() - best_earlier) < threshold
               for df in recent if primary_metric in df.columns and not df.empty)
```

### Default thresholds

- `primary_metric="csc_last_n_mean"` — 用 CSC 而不是 raw corr，因為 corr 可以靠 copy benchmark 就有
- `threshold=2e-4` — Numerai 經驗值，US weekly 5-day forward return scale
- `n_required=2` — 連續 2 個 round 都失敗先 stop（一個 round 可能純運氣差）

### 點樣 calibrate threshold

如果你嘅 baseline corr_mean 係 0.03（30 bps），一個 「有意義」 嘅 improvement 通常係 3-5 bps（10-15% relative）。所以 threshold ~2-5e-4 啱用。

如果你 baseline 細到 0.005，threshold 就要降到 5e-5 否則永遠 plateau。

---

## 5. 經典 Sweep Dimensions（按 research question 分類）

### Q1：新 target 有冇 signal？

```python
variants = [
    {"data.target_col": "target_excess_5d"},   # default
    {"data.target_col": "target_zscore_5d"},
    {"data.target_col": "target_binned_5d"},
    {"data.target_col": "target_excess_21d"},  # 不同 horizon
]
```

### Q2：Tree model size 點 calibrate？

```python
# 唔好同時 sweep 多個 hyperparameter — 揀一個 dominant 嘅
variants = [
    {"model.params.num_leaves": 15,  "model.params.n_estimators": 200},
    {"model.params.num_leaves": 31,  "model.params.n_estimators": 300},
    {"model.params.num_leaves": 63,  "model.params.n_estimators": 500},
    {"model.params.num_leaves": 127, "model.params.n_estimators": 800},
]
# 注意：num_leaves up → 需要降 learning_rate 補償
```

### Q3：Learning rate 同 estimators 嘅 trade-off

```python
# 「相同 effective tree count」配對：lr × n_est ≈ constant
variants = [
    {"model.params.learning_rate": 0.001, "model.params.n_estimators": 3000},
    {"model.params.learning_rate": 0.003, "model.params.n_estimators": 1000},
    {"model.params.learning_rate": 0.01,  "model.params.n_estimators": 300},
    {"model.params.learning_rate": 0.03,  "model.params.n_estimators": 100},
]
```

### Q4：Feature set sensitivity

```python
variants = [
    {"data.feature_set": "small"},  # 16 features (baseline)
    {"data.feature_set": "all"},    # 30 features
]
# 通常只係兩個 — 加 features 嘅 ROI 通常細
```

### Q5：CV mode sensitivity

```python
variants = [
    {"training.cv.mode": "expanding", "training.cv.embargo": 4},
    {"training.cv.mode": "expanding", "training.cv.embargo": 8},  # 更保守
    {"training.cv.mode": "blocked",   "training.cv.embargo": 4},
]
```

### Q6：Ensemble 提升

```python
variants = [
    # Baseline LGBM 自己
    # No variant (just include_base=True)

    # + Ridge 為 noise reducer
    {"model.type": "EnsembleAverage",
     "model.params": {
         "sub_models": [
             {"type": "LGBMRegressor", "params": {"n_estimators": 300, "learning_rate": 0.02}},
             {"type": "Ridge", "params": {"alpha": 5.0}},
         ],
         "weights": [0.7, 0.3],
     }},

    # + XGB 為 algorithmic diversity
    {"model.type": "EnsembleAverage",
     "model.params": {
         "sub_models": [
             {"type": "LGBMRegressor", "params": {"n_estimators": 300}},
             {"type": "XGBRegressor", "params": {"n_estimators": 300}},
         ],
         "weights": [0.5, 0.5],
     }},
]
```

---

## 6. 完整 Multi-Round Programmatic Workflow

```python
"""
research_loop.py — 自動 run rounds 直到 plateau
"""
from pathlib import Path
import pandas as pd
from core.config import load_config
from core.experiment import run_round, plateau_reached, apply_variant


def find_winner(round_df: pd.DataFrame, primary: str = "csc_last_n_mean") -> str:
    """Return the config name with the best primary metric."""
    valid = round_df.dropna(subset=[primary])
    if valid.empty:
        return None
    return valid.loc[valid[primary].idxmax(), "name"]


def build_winner_config(round_df, base_cfg, variant_for_winner):
    """從 round summary 找 winner，再 apply 返佢嘅 variant 落 base。"""
    winner_name = find_winner(round_df)
    if winner_name is None or winner_name == base_cfg["_meta"]["config_name"]:
        return base_cfg  # base 贏咗，唔變
    # 從 variant list 揾返 winner 用嘅 dict
    for v in variant_for_winner:
        suffix_key = list(v.keys())[0].split(".")[-1]
        if suffix_key in winner_name:
            return apply_variant(base_cfg, v)
    return base_cfg


# ────────────────────────────────────────────────────────────────────────
# Round 0: Baseline
# ────────────────────────────────────────────────────────────────────────
ROOT = Path("experiments")
base = load_config("baselines/lgbm_baseline_small.py")
round_summaries = []

# ────────────────────────────────────────────────────────────────────────
# Round 1: Target sweep
# ────────────────────────────────────────────────────────────────────────
v1 = [
    {"data.target_col": "target_zscore_5d"},
    {"data.target_col": "target_binned_5d"},
    {"data.target_col": "target_excess_21d"},
]
r1 = run_round(base, v1, ROOT / "round1_target_sweep")
round_summaries.append(r1)
base = build_winner_config(r1, base, v1)
print(f"[Round 1 winner] target_col={base['data']['target_col']}")

# ────────────────────────────────────────────────────────────────────────
# Round 2: Tree size sweep (on Round 1 winner)
# ────────────────────────────────────────────────────────────────────────
v2 = [
    {"model.params.num_leaves": 15,  "model.params.n_estimators": 200},
    {"model.params.num_leaves": 63,  "model.params.n_estimators": 500},
    {"model.params.num_leaves": 127, "model.params.n_estimators": 800},
]
r2 = run_round(base, v2, ROOT / "round2_tree_size")
round_summaries.append(r2)
base = build_winner_config(r2, base, v2)

if plateau_reached(round_summaries):
    print("[plateau] stopping after round 2")
else:
    # ────────────────────────────────────────────────────────────────
    # Round 3: Learning rate sweep
    # ────────────────────────────────────────────────────────────────
    v3 = [
        {"model.params.learning_rate": 0.005, "model.params.n_estimators": 1000},
        {"model.params.learning_rate": 0.01,  "model.params.n_estimators": 500},
        {"model.params.learning_rate": 0.05,  "model.params.n_estimators": 100},
    ]
    r3 = run_round(base, v3, ROOT / "round3_lr_sweep")
    round_summaries.append(r3)
    base = build_winner_config(r3, base, v3)

    if plateau_reached(round_summaries):
        print("[plateau] stopping after round 3")

# ────────────────────────────────────────────────────────────────────────
# Scale phase — 最佳 config 跑 full data + feature_set='all'
# ────────────────────────────────────────────────────────────────────────
scale = apply_variant(base, {
    "data.downsampled": False,
    "data.feature_set": "all",
    "training.cv.last_n_eras": 200,
})
scale_results = run_round(scale, [], ROOT / "final_scale", include_base=True)
print("[FINAL]", scale_results.iloc[0].to_dict())
```

呢個係一個完整 **自動 research loop**。AI agent 可以直接 run，或者你手動行每 round 之後睇 result 先 decide 下個 round。

---

## 7. 點樣 Avoid Common Pitfalls

### Pitfall #1：Multi-variable variants 太多

❌
```python
{"model.params.learning_rate": 0.005, "model.params.num_leaves": 127,
 "data.feature_set": "all", "data.target_col": "target_zscore_5d"}
```
你 win 咗但唔知邊個 change 係 driver。下次 reproduce 唔到。

✅ 一次只變一個。要 combine multiple changes，做 sequential rounds。

### Pitfall #2：每個 round variants 太多

Numerai 推薦 4-5 個 variants per round。你 sweep 20 個就會：
- 跑得慢（scout phase 都半個鐘）
- Multiple comparison 問題嚴重
- 你唔會 spend time 認真睇每個 result

**4-5 個 maximum** — 超過就拆做 2 個 rounds。

### Pitfall #3：Tune CV mode/embargo 嘅 leakage

CV settings 唔係 hyperparameter — 佢哋係 **methodology**。你唔應該 sweep `embargo=4` vs `embargo=8` 然後揀 corr 最高個個，因為 `embargo=4` 容易 leak →「贏」CV 但 OOS 一樣冧。

Sweep 用嚟 verify robustness（兩個 setting 都贏 baseline 至 confident），唔係 揀 winner。

### Pitfall #4：忽略 `csc_last_n` vs `csc_mean`

`csc_mean` 包括好耐之前嘅 eras。一個 model 喺 2018-2020 work、2024-2026 死亡：

```
csc_mean      = +0.018  ← 睇落唔錯
csc_last_n_mean (last 100 eras) = -0.005  ← 而家其實冇 signal
```

優先用 `csc_last_n_mean` — 反映近期 regime。`csc_mean` 做 tiebreaker。

### Pitfall #5：唔做 sanity baseline

每個 sweep 都要 include base config 做 reference。新 model `csc = +0.025` 睇落勁，但 base 都係 `+0.024` 嘅話 → 你嘅 change 冇用。

`include_base=True`（default）強制咗呢個紀律。

---

## 下篇預告

**第 4 篇 — Complete Code Reference**：將所有 source files 集中 reference，every function 嘅 signature 同 contract，CLI usage、config schema、output format 全部 documented。

之後 **第 5 篇 — Practical Walkthrough**：用真實 FinLab data run 一個完整 4-round research，貼真實 numbers 同 plot，最後 deploy 落 `sim()` 做 trasaction-cost-aware backtest。
