# 第 2 篇：Pipeline Deep-Dive — Data → Features → CV → Metrics

> Series: *FinLab Agentic ML for US Stocks*
> 2 / 5 — Core Pipeline

---

呢篇開 hood，行勻成個 `core/` package 嘅 hot path：由 FinLab raw data 入到 wide-format feature DataFrame，stack 成 long-format parquet，做 era-based CV，最後出 `results.json`。每段都有完整 code，可以直接 copy 落你自己 project。

---

## 1. Universe Construction（防 lookahead）

US market 上 ~8,000 stocks，但你唔可以全部 train。Numerai 嘅做法係 fixed universe，FinLab 上面我哋用 **rolling top-N by dollar volume**，加埋 quality gates。

```python
# core/data.py
def build_universe_mask(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    top_n: int = 500,
    min_price: float = 5.0,
    rolling_window: int = 60,
    min_periods: int = 20,
    extreme_threshold: float = 0.5,
    extreme_lookback: int = 252,
) -> pd.DataFrame:
    """Defensible US universe mask. 3 layers:
      1. Rolling dollar-volume top-N (60d mean, min_periods=20).
      2. Minimum price filter (>$5).
      3. Rolling extreme-move exclusion (|daily return| >= 50% in past 252d
         → excluded from T+1 onward; uses .shift(1) to avoid lookahead).
    """
    dollar_vol = (close * volume).rolling(rolling_window, min_periods=min_periods).mean()
    top_mask = dollar_vol.rank(axis=1, ascending=False, method="first") <= top_n

    price_mask = close > min_price

    rets = close.pct_change()
    extreme = rets.abs() >= extreme_threshold
    exclude = (
        extreme.rolling(extreme_lookback, min_periods=1).max()
        .shift(1).fillna(0).astype(bool)
    )

    return (top_mask & price_mask & ~exclude).fillna(False)
```

### 三個關鍵 design decision

**Why `min_periods=20` 唔係 `60`?**
新上市嘅 stock 可以一個月後就有資格入 universe，唔需要等足 60 日。

**Why `.shift(1)` 喺 extreme-move filter?**
個 stock 喺日 T 有 50%+ 跳動，**你 live trading 喺 T 嗰日唔知會發生**。所以個 exclusion 應該 **由 T+1 開始**，唔係 T。直接 `extreme.rolling(252).max() > 0` 會將 T 嗰日嘅 stock 都剔出 universe — 呢個係典型 lookahead bias。

**Why top-500 唔係 top-3000?**
- Adjusted price clean
- Execution slippage 細
- 個別 idiosyncratic event 唔會 dominate portfolio
- Downsampled scout phase 用 top-200，scale phase 用 top-500

---

## 2. Eras — 將 dates 變成 sequential buckets

```python
# core/data.py
def make_eras(index: pd.DatetimeIndex, rebalance_freq: str = "W-FRI") -> pd.Series:
    """Each rebalance period = one era. Returns int-coded Series indexed by date."""
    periods = pd.Series(index, index=index).dt.to_period(_pandas_period(rebalance_freq))
    codes = periods.astype("category").cat.codes
    return codes.astype(int).rename("era")
```

每個 Friday 變成一個 era。如果你個 rebalance 係 monthly，用 `"M"`。

**Numerai 嘅 era 對應 1 個 trading week**，所以 5-day forward return 對應 1 個 era 嘅 horizon。我哋 keep 同樣 convention。

---

## 3. Features — 16 + 14 = 30 條 features

兩個 feature sets：

```python
# core/features.py
def feature_set_small(prices):
    close, high, low, volume = prices["close"], prices["high"], prices["low"], prices["volume"]
    feats = {
        "mom_21d":   momentum(close, 21),
        "mom_63d":   momentum(close, 63),
        "mom_126d":  momentum(close, 126),
        "vol_20d":   volatility(close, 20),
        "rsi_14d":   rsi(close, 14),
        "ma_20_60":  ma_ratio(close, 20, 60),
        "dd_60d":    drawdown(close, 60),
        "logdv_20d": dollar_volume_log(close, volume, 20),
    }
    # Cross-sectional rank 版本 — 對 tree model 同 linear 都有幫助
    ranked = {f"{k}_rank": cs_rank(v) for k, v in feats.items()}
    feats.update(ranked)
    return feats
```

### Cross-sectional rank 點解咁重要

US stock universe 嘅 momentum 可以由 -50% 跳到 +200%，distribution 極度 skew。直接餵 raw value 入 tree model：
- Leaf splits 集中喺極端 tail
- 跨 era 嘅 distribution 唔 stable
- 一個 regime shift 就破壞

Cross-sectional rank（每日內排第幾百分位）：
- Bounded `[0, 1]`
- 跨 era distribution stable
- 同 Numerai 嘅 `quintile_rank` features 相同 philosophy

每條 raw feature 都同時 ship 一個 `_rank` 版本，由 model 自己揀邊個有用。

---

## 4. Labels — 4 個 flavour

```python
# core/labels.py
LABEL_TYPES = ("raw", "excess", "zscore", "binned")
```

| Label type | Formula                                          | 何時用                                   |
|------------|--------------------------------------------------|------------------------------------------|
| `raw`      | `close[t+5] / close[t] - 1`                      | 你想 predict absolute return             |
| `excess`   | `raw − cs_mean(raw)`                             | Long-short 中性策略（預設）              |
| `zscore`   | `(raw − μ) / σ`，per era                         | Loss function 對 scale 敏感（neural net）|
| `binned`   | Per-era 5-quantile，output ∈ {0, 0.25, ..., 1.0}| Classification 模型 + ordinal target     |

```python
def build_labels(close, eras, horizon_days=5, label_type="excess", n_bins=5):
    fwd = close.shift(-horizon_days) / close - 1.0
    if label_type == "raw":
        return fwd
    if label_type == "excess":
        return fwd.sub(fwd.mean(axis=1), axis=0)
    ...
```

⚠️ **forward return uses `shift(-h)`**，意思係 row `t` 嘅 label = `close[t+h] / close[t] - 1`。最後 `h` 個 row 會係 NaN — pipeline 會自動 drop。

---

## 5. Wide → Long — 同 Numerai 嘅 parquet shape 一致

```python
# core/data.py
def wide_to_long(feature_dict, universe_mask, eras):
    pieces = []
    common_index = universe_mask.index
    common_cols = universe_mask.columns
    masked = universe_mask.loc[common_index, common_cols]

    for name, df in feature_dict.items():
        aligned = df.reindex(index=common_index, columns=common_cols)
        stacked = aligned.where(masked).stack().rename(name)
        pieces.append(stacked)

    out = pd.concat(pieces, axis=1).dropna(how="all")
    out.index.names = ["datetime", "ticker"]
    out = out.reset_index()
    out["era"] = out["datetime"].map(eras)
    out = out.dropna(subset=["era"])
    out["era"] = out["era"].astype(int)
    return out
```

Output shape:

```
   datetime    ticker  era  mom_21d  mom_63d  ...  target_excess_5d
0  2017-01-06  AAPL    0    0.014    0.058    ...  0.0021
1  2017-01-06  MSFT    0   -0.003    0.022    ...  -0.0019
2  2017-01-13  AAPL    1    0.018    0.061    ...  0.0034
...
```

呢個 layout 同 Numerai `v5.2/full.parquet` 一模一樣（佢用 `id` 我用 `ticker`）。所有 downstream code 都假定呢個 schema。

---

## 6. CV — Era-based Expanding + Embargo

```python
# core/cv.py
def era_cv_splits(eras, n_splits=5, embargo=4, mode="expanding", min_train_eras=52):
    eras_sorted = sorted(set(int(e) for e in eras))
    fold_size = len(eras_sorted) // n_splits
    remainder = len(eras_sorted) % n_splits

    splits = []
    for i in range(n_splits):
        start = i * fold_size
        end = (i + 1) * fold_size + (remainder if i == n_splits - 1 else 0)
        val_eras = eras_sorted[start:end]
        if not val_eras:
            continue
        val_start, val_end = val_eras[0], val_eras[-1]

        if mode == "expanding":
            train_eras = [e for e in eras_sorted if e < val_start - embargo]
        else:  # blocked
            train_eras = [e for e in eras_sorted
                          if e < val_start - embargo or e > val_end + embargo]

        if len(train_eras) >= min_train_eras:
            splits.append((train_eras, val_eras))

    return splits
```

### Visualization：100 eras, 5 splits, embargo=4

```
expanding mode:

fold 0:                                          [val 0-19]
fold 1: [train 0-15]   ──embargo (16-19)──       [val 20-39]
fold 2: [train 0-35]   ──embargo (36-39)──       [val 40-59]
fold 3: [train 0-55]   ──embargo (56-59)──       [val 60-79]
fold 4: [train 0-75]   ──embargo (76-79)──       [val 80-99]
                                                          ↑
                                              fold 0 skipped because
                                              not enough train eras
```

### 點解 `min_train_eras=52` 重要

第一個 fold 嘅 val 係 era 0-19，train 係 **空** 嘅。如果你硬 train 一個 empty dataset model，會 crash 或者出 garbage。直接 skip 呢 fold。

`52` ≈ 一年 weekly data，可以 fit 一個有意義嘅 model。

### Embargo 點 calibrate

```
embargo ≥ ceil(forward_return_horizon / era_length)
```

- horizon = 5 days, era = 1 week (5 days) → embargo ≥ 1
- horizon = 21 days, era = 1 week → embargo ≥ 5
- 安全起見：用 `horizon × 2` 或者 `horizon × 4` 都唔 hurt（少少 train data）

---

## 7. OOF Predictions

```python
# core/cv.py
def build_oof_predictions(long_df, feature_cols, target_col, model_factory,
                          n_splits=5, embargo=4, mode="expanding", min_train_eras=52,
                          sample_weight_col=None, verbose=True):
    df = long_df.copy()
    df["oof_pred"] = np.nan
    df["fold"] = -1

    splits = era_cv_splits(df["era"].unique(), n_splits, embargo, mode, min_train_eras)

    for fold_id, (train_eras, val_eras) in enumerate(splits):
        train_mask = df["era"].isin(train_eras) & df[target_col].notna()
        val_mask = df["era"].isin(val_eras)

        X_train = df.loc[train_mask, feature_cols]
        y_train = df.loc[train_mask, target_col]
        X_val = df.loc[val_mask, feature_cols]

        if verbose:
            print(f"[fold {fold_id}] train eras {train_eras[0]}–{train_eras[-1]} "
                  f"({len(X_train)} rows), val {val_eras[0]}–{val_eras[-1]} ({len(X_val)} rows)")

        model = model_factory()  # fresh model per fold
        fit_kwargs = {}
        if sample_weight_col and sample_weight_col in df.columns:
            fit_kwargs["sample_weight"] = df.loc[train_mask, sample_weight_col].values
        model.fit(X_train, y_train, **fit_kwargs)

        df.loc[val_mask, "oof_pred"] = model.predict(X_val)
        df.loc[val_mask, "fold"] = fold_id

    return df
```

⚠️ **Fresh model per fold** — 唔好 `model = model_factory()` 喺 loop 外面再 `.fit()` 喺 loop 入面。Tree model 唔 reset state，每個 fold 都要 brand new estimator。

---

## 8. Metrics — Per-era Spearman + CSC

### Per-era Spearman

```python
# core/metrics.py
from scipy.stats import spearmanr

def per_era_spearman(df, pred_col, target_col):
    def _one(grp):
        a, b = grp[pred_col].values, grp[target_col].values
        mask = ~(np.isnan(a) | np.isnan(b))
        if mask.sum() < 3:
            return np.nan
        if np.std(a[mask]) == 0 or np.std(b[mask]) == 0:
            return 0.0
        return spearmanr(a[mask], b[mask]).correlation
    return df.groupby("era").apply(_one).rename("corr")
```

點解唔用 Pearson？因為 prediction 嘅 absolute scale 唔重要 — 你只關心 **排名邊個 stock top decile**。Spearman 對 monotonic 變換 invariant。

### CSC — BMC 嘅核心

```python
def custom_signal_contribution(df, pred_col, benchmark_col, target_col):
    def _one(grp):
        p, b, t = grp[pred_col].values, grp[benchmark_col].values, grp[target_col].values
        mask = ~(np.isnan(p) | np.isnan(b) | np.isnan(t))
        if mask.sum() < 3:
            return np.nan
        p, b, t = p[mask], b[mask], t[mask]
        if np.std(b) == 0 or np.std(p) == 0:
            return 0.0
        # Orthogonalize p vs b (per era)
        beta = np.cov(p, b, ddof=0)[0, 1] / np.var(b)
        residual = p - beta * b
        if np.std(residual) == 0:
            return 0.0
        return spearmanr(residual, t).correlation
    return df.groupby("era").apply(_one).rename("csc")
```

呢個 metric 答緊一個非常 sharp 嘅問題：

> 如果我已經 trade 緊 126-day momentum，你個 ML model 仲可以為我 contribute 幾多 incremental signal？

CSC > 0：有 — keep tuning
CSC ≈ 0：冇 — 你只係另一個 momentum model
CSC < 0：worse than 0 → 你個 model 對 benchmark 有 negative anti-signal，已經 overfit

---

## 9. Pipeline Orchestration

```python
# core/pipeline.py（簡化）
def run_experiment(cfg, output_dir):
    write_config_snapshot(cfg, output_dir)

    df = load_full_data(version=cfg["data"]["data_version"],
                        downsampled=cfg["data"].get("downsampled", False))
    df = df[(df["datetime"] >= cfg["data"]["start_date"]) &
            (df["datetime"] <= cfg["data"]["end_date"])]

    bench_col = cfg["model"].get("benchmark_col", "momentum_126d")
    bench_df = load_benchmark_models(version=cfg["data"]["data_version"])
    if bench_df is not None:
        df = df.merge(bench_df[["datetime", "ticker", bench_col]],
                      on=["datetime", "ticker"], how="left")

    target_col = cfg["data"].get("target_col", "target_excess_5d")
    feature_cols = _resolve_feature_cols(df, cfg["data"]["feature_set"], cfg)
    df = df.dropna(subset=[target_col])
    df[feature_cols] = df[feature_cols].fillna(cfg["preprocessing"].get("fill_na", 0.0))

    factory = make_factory(cfg["model"]["type"], cfg["model"]["params"])
    cv_cfg = cfg["training"]["cv"]
    df = build_oof_predictions(df, feature_cols, target_col, factory,
                               n_splits=cv_cfg["n_splits"], embargo=cv_cfg["embargo"],
                               mode=cv_cfg["mode"], min_train_eras=cv_cfg.get("min_train_eras", 52))

    results = compute_results(df, "oof_pred", target_col, bench_col,
                              last_n_eras=cv_cfg.get("last_n_eras", 200))

    # Persist
    df[["datetime", "ticker", "era", target_col, "oof_pred", "fold"]] \
        .to_parquet(output_dir / "predictions" / "oof_predictions.parquet")
    (output_dir / "results" / "results.json").write_text(
        json.dumps(results, indent=2, default=str))
    return results
```

冇任何 `if model_type == "..."` 嘅 if-else，冇 `if feature_set == "all"` 嘅 hardcode。所有 branching 都 push 落 config 或者 specialized module。

---

## 10. Smoke Test — 35 行 reproduce 全部

```python
# verify everything works on synthetic data
import numpy as np, pandas as pd
from core import features, labels, metrics, cv, data
from core.model_factory import make_factory

np.random.seed(0)
dates = pd.date_range("2020-01-01", periods=400, freq="B")
tix = [f"T{i:02d}" for i in range(30)]
close = pd.DataFrame(np.exp(np.cumsum(np.random.randn(400, 30) * 0.01, axis=0)) * 100,
                    index=dates, columns=tix)
volume = pd.DataFrame(np.random.rand(400, 30) * 1e7 + 1e6, index=dates, columns=tix)
prices = {"close": close, "open": close, "high": close*1.01, "low": close*0.99, "volume": volume}

uni = data.build_universe_mask(close, volume, top_n=20, min_price=1)
eras = data.make_eras(dates, "W-FRI")
feats = features.feature_set_small(prices)
labs = {"target_excess_5d": labels.build_labels(close, eras, 5, "excess")}

long_df = data.wide_to_long({**feats, **labs}, uni, eras).dropna(subset=["target_excess_5d"])
feat_cols = [c for c in long_df.columns if c not in ("datetime", "ticker", "era")
             and not c.startswith("target_")]
long_df[feat_cols] = long_df[feat_cols].fillna(0)

# Attach benchmark
bench = features.cs_rank(features.momentum(close, 60))
bench_long = data.wide_to_long({"momentum_126d": bench}, uni, eras)
long_df = long_df.merge(bench_long[["datetime", "ticker", "momentum_126d"]],
                        on=["datetime", "ticker"], how="left")

factory = make_factory("LGBMRegressor",
                       {"n_estimators": 30, "learning_rate": 0.05,
                        "num_leaves": 7, "min_data_in_leaf": 50, "verbose": -1})
oof = cv.build_oof_predictions(long_df, feat_cols, "target_excess_5d", factory,
                                n_splits=3, embargo=2, mode="expanding", min_train_eras=5)

res = metrics.compute_results(oof, "oof_pred", "target_excess_5d", "momentum_126d", last_n_eras=10)
print(f"corr_mean = {res['corr']['mean']:+.4f}")
print(f"csc_mean  = {res['csc']['mean']:+.4f}")
```

呢個係我 dev 過程入面實際 verify 過嘅 smoke test — 證明 pipeline end-to-end 行得通，random data 自然 corr ≈ 0。

---

## 下篇預告

**第 3 篇 — Experiment Engine**：點樣由 single-run 升級做 round-based sweep、Numerai 嘅 「one variable per variant」 紀律、`apply_variant()` 嘅 dotted-path mechanism、同 plateau detection 嘅 stop rule。
