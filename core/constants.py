"""Repo-wide constants and default paths."""
from __future__ import annotations
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_OUTPUT_DIR = BASE_DIR / "experiments"
DEFAULT_BASELINES_DIR = BASE_DIR / "baselines"

# Benchmark model identifier — analogous to Numerai's v52_lgbm_ender20.
# CSC (Custom Signal Contribution) is computed relative to this benchmark.
DEFAULT_BENCHMARK_MODEL = "momentum_126d"

# Universe defaults
UNIVERSE_SIZE_DEFAULT = 500
UNIVERSE_DOWNSAMPLE_SIZE = 200       # smaller universe for scout-phase runs
ERA_DOWNSAMPLE_FACTOR = 4            # every 4th week becomes a "downsampled era"

# Era column name (we treat each rebalance week as an era, like Numerai)
ERA_COL = "era"
ID_COL = "ticker"
DATE_COL = "datetime"
TARGET_COL = "target_excess_5d"
