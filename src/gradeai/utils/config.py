"""Load experiment configs. A config may say `inherit: <path relative to configs/>`.

The child is deep-merged over the parent, so an ablation file only lists the one key it changes.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from gradeai.utils.paths import CONFIGS_DIR


def _deep_merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def load_config(path: str | Path, configs_dir: Path = CONFIGS_DIR) -> dict[str, Any]:
    """Load a YAML config, resolving `inherit` chains. Returns a plain dict."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = configs_dir / path
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent is None:
        return cfg
    return _deep_merge(load_config(configs_dir / parent, configs_dir), cfg)
