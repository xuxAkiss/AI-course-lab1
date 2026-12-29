"""YAML configuration loading, CLI override merging, and JSON serialization."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

import yaml


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update nested dictionaries without mutating inputs."""
    result = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_update(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file, supporting optional `base_config` inheritance."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_ref = cfg.pop("base_config", None)
    if base_ref:
        base_path = (path.parent / base_ref).resolve()
        base_cfg = load_config(base_path)
        cfg = deep_update(base_cfg, cfg)
    return cfg


def parse_scalar(val: str) -> Any:
    """Parse CLI dot-override string values into Python types via YAML safe_load."""
    try:
        return yaml.safe_load(val)
    except Exception:
        return val


def merge_overrides(cfg: Dict[str, Any], overrides: list[str] | None) -> Dict[str, Any]:
    """Apply `key.subkey=value` CLI overrides onto a config dictionary."""
    if not overrides:
        return cfg
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}', expected 'key.path=value'")
        key_path, raw_val = item.split("=", 1)
        keys = key_path.strip().split(".")
        cursor = out
        for k in keys[:-1]:
            if k not in cursor or not isinstance(cursor[k], dict):
                cursor[k] = {}
            cursor = cursor[k]
        cursor[keys[-1]] = parse_scalar(raw_val.strip())
    return out


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Write JSON safely with UTF-8 encoding and parent directory creation."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
