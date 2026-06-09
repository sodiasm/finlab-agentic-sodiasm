"""Small LightGBM baseline. Scout-phase default.
Fast (~3 min on downsampled), good signal floor.
"""
CONFIG = {
    "data": {
        "data_version": "v1",
        "downsampled": True,
        "start_date": "2017-01-01",
        "end_date": "2024-12-31",
        "rebalance_freq": "W-FRI",
        "feature_set": "small",
        "target_col": "target_excess_5d",
    },
    "model": {
        "type": "LGBMRegressor",
        "benchmark_col": "momentum_126d",
        "params": {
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
        "fill_na": 0.0,
    },
    "training": {
        "cv": {
            "enabled": True,
            "n_splits": 5,
            "embargo": 4,
            "mode": "expanding",
            "min_train_eras": 52,
            "last_n_eras": 100,
        },
    },
    "output": {
        "output_dir": "baselines/lgbm_baseline_small",
    },
}
