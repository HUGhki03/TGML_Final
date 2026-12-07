"""Read the project's frozen parameters and optional smoke overrides."""

from pathlib import Path

import yaml


def project_root() -> Path:
    """Return the checkout containing the src and configs directories."""
    return Path(__file__).resolve().parents[2]


def _merge(base: dict, overrides: dict) -> None:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def load_config(path: str = "configs/frozen.yaml", smoke: bool = False) -> dict:
    """Load YAML parameters, resolving relative paths from the checkout.

    Smoke overrides replace leaves (including lists) recursively.
    """
    with (project_root() / path).open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    overrides = cfg.pop("smoke", {})
    if smoke:
        _merge(cfg, overrides)
    return cfg
