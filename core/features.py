"""Feature engineering. Computed wide (date × ticker), then stacked to long.

Three categories, mirroring Numerai's mixed feature set:
  - technicals: momentum, volatility, RSI, MA crossovers, drawdown
  - fundamentals: TTM P/E, P/B, ROE, FCF yield (computed from raw quarterly)
  - cross-sectional ranks: each raw feature also gets a per-day cs-rank version

All features are designed to be POINT-IN-TIME safe:
  - .shift(1) is applied at the END (in pipeline) when the same-day OHLCV
    is used to predict same-day close — never assume "today's high" is known
    at "today's open" decision time.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Technical features
# ---------------------------------------------------------------------------

def momentum(close: pd.DataFrame, window: int) -> pd.DataFrame:
    return close / close.shift(window) - 1.0


def volatility(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    return close.pct_change().rolling(window, min_periods=max(5, window // 2)).std()


def rsi(close: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def ma_ratio(close: pd.DataFrame, short: int = 20, long: int = 60) -> pd.DataFrame:
    return close.rolling(short, min_periods=short // 2).mean() / close.rolling(
        long, min_periods=long // 2
    ).mean() - 1.0


def drawdown(close: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    roll_max = close.rolling(window, min_periods=window // 2).max()
    return close / roll_max - 1.0


def dollar_volume_log(close: pd.DataFrame, volume: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    dv = (close * volume).rolling(window, min_periods=window // 2).mean()
    return np.log(dv.replace(0, np.nan))


def hl_spread(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Average (H - L) / C — proxy for realized range."""
    return ((high - low) / close).rolling(window, min_periods=window // 2).mean()


# ---------------------------------------------------------------------------
# Cross-sectional transforms (applied to any feature)
# ---------------------------------------------------------------------------

def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row (per-day) percentile rank in [0, 1]."""
    return df.rank(axis=1, pct=True)


def cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0, np.nan)
    return df.sub(mean, axis=0).div(std, axis=0)


# ---------------------------------------------------------------------------
# Feature set builders — each returns dict[name -> wide DataFrame]
# ---------------------------------------------------------------------------

def feature_set_small(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Small feature set: 8 features, used by lgbm_baseline_small."""
    close = prices["close"]
    high, low, volume = prices["high"], prices["low"], prices["volume"]
    feats = {
        "mom_21d": momentum(close, 21),
        "mom_63d": momentum(close, 63),
        "mom_126d": momentum(close, 126),
        "vol_20d": volatility(close, 20),
        "rsi_14d": rsi(close, 14),
        "ma_20_60": ma_ratio(close, 20, 60),
        "dd_60d": drawdown(close, 60),
        "logdv_20d": dollar_volume_log(close, volume, 20),
    }
    # Add cs-rank version of each (mirrors Numerai's binned features)
    ranked = {f"{k}_rank": cs_rank(v) for k, v in feats.items()}
    feats.update(ranked)
    return feats


def feature_set_all(prices: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Larger feature set: small + more horizons + range features."""
    close = prices["close"]
    high, low, volume = prices["high"], prices["low"], prices["volume"]
    feats = feature_set_small(prices)
    extras = {
        "mom_5d": momentum(close, 5),
        "mom_252d": momentum(close, 252),
        "vol_60d": volatility(close, 60),
        "rsi_28d": rsi(close, 28),
        "ma_60_200": ma_ratio(close, 60, 200),
        "dd_252d": drawdown(close, 252),
        "hl_spread_20d": hl_spread(high, low, close, 20),
    }
    extras_ranked = {f"{k}_rank": cs_rank(v) for k, v in extras.items()}
    feats.update(extras)
    feats.update(extras_ranked)
    return feats


FEATURE_SETS = {
    "small": feature_set_small,
    "all": feature_set_all,
}


def get_feature_set(name: str) -> callable:
    if name not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set={name}. Available: {list(FEATURE_SETS)}")
    return FEATURE_SETS[name]


def list_feature_columns(name: str, prices: dict[str, pd.DataFrame]) -> list[str]:
    """Return ordered feature column names. Useful for inference bundles."""
    return list(get_feature_set(name)(prices).keys())
