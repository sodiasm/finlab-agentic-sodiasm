"""Config loader. Configs are Python files exporting a CONFIG dict.

Mirrors Numerai's pattern: each config is fully self-describing, can be
diffed/version-controlled, and contains nothing the pipeline has to guess.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
from copy import deepcopy

REQUIRED_TOP_LEVEL = ("data", "model", "training", "output")


def load_config(path: str | Path) -> dict:
    """Load a CONFIG dict from a .py file. Validates top-level keys."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"_cfg_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "CONFIG"):
        raise ValueError(f"{path} must define a top-level CONFIG dict")
    cfg = deepcopy(module.CONFIG)
    _validate(cfg, path)
    cfg.setdefault("_meta", {})["config_path"] = str(path)
    cfg["_meta"]["config_name"] = path.stem
    return cfg


def _validate(cfg: dict, path: Path) -> None:
    missing = [k for k in REQUIRED_TOP_LEVEL if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing required top-level keys: {missing}")

    model = cfg["model"]
    if "type" not in model:
        raise ValueError(f"{path}: model.type is required")
    if "params" not in model:
        raise ValueError(
            f"{path}: model.params must be specified explicitly "
            "(pipeline never sets model defaults — keep all model state in the config)"
        )

    data = cfg["data"]
    for k in ("start_date", "end_date", "rebalance_freq"):
        if k not in data:
            raise ValueError(f"{path}: data.{k} is required")

    training = cfg["training"]
    cv = training.get("cv", {})
    if cv.get("enabled", True):
        for k in ("n_splits", "embargo", "mode"):
            if k not in cv:
                raise ValueError(f"{path}: training.cv.{k} is required when cv.enabled")


def write_config_snapshot(cfg: dict, output_dir: Path) -> Path:
    """Write a JSON snapshot of the config used for this run (for reproducibility)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = output_dir / "config_snapshot.json"
    # Make JSON-safe (configs may contain Path objects, etc.)
    safe = json.loads(json.dumps(cfg, default=str))
    snapshot_path.write_text(json.dumps(safe, indent=2))
    return snapshot_path
