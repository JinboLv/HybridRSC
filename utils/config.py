"""Resolve shared defaults and a model-specific YAML configuration."""
from copy import deepcopy
from pathlib import Path

import yaml


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def load_config(path=None, *, default_variant=None):
    with (CONFIG_DIR / "default.yaml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if default_variant is not None:
        config["model"]["variant"] = default_variant
        if path is None:
            return config
    path = Path(path) if path else CONFIG_DIR / "hybridrsc_m.yaml"
    with path.open(encoding="utf-8") as handle:
        overrides = yaml.safe_load(handle) or {}
    if not isinstance(overrides, dict):
        raise ValueError("A configuration must contain a YAML mapping")
    return _merge(config, overrides)


def save_config(config, path):
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
