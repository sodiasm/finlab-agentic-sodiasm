"""Deep LightGBM baseline. Scale-phase default — slower, full feature set,
no era downsample. Use this only after a config has won on the small baseline.
"""
CONFIG = {
    "data": {
        "data_version": "v1",
        "downsampled": False,
        "start_date": "2017-01-01",
        "end_date": "2024-12-31",
        "rebalance_freq": "W-FRI",
        "feature_set": "all",
        "target_col": "target_excess_5d",
    },
    "model": {
        "type": "LGBMRegressor",
        "benchmark_col": "momentum_126d",
        "params": {
            "n_estimators": 3000,
            "learning_rate": 0.003,
            "max_depth": 8,
            "num_leaves": 128,
            "min_data_in_leaf": 1000,
            "colsample_bytree": 0.3,
            "subsample": 0.8,
            "subsample_freq": 1,
            "random_state": 1337,
        },
    },
    "preprocessing": {
        "fill_na": 0.0,
    },
    "training": {
        "cv": {
            "enabled": True,
            "n_splits": 5,
            "embargo": 4,
            "mode": "expanding",
            "min_train_eras": 104,
            "last_n_eras": 200,
        },
    },
    "output": {
        "output_dir": "baselines/lgbm_baseline_deep",
    },
}
