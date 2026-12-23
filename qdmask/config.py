"""Read configs/*.yaml and compute a digest of the config, stored with every training run."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import yaml

from .paths import ROOT


def load_config(path: str | None = None) -> dict:
    """Path argument first, then the QD_CONFIG environment variable (set by run_matrix.py --config for its children), then configs/base.yaml."""
    p = Path(path or os.environ.get("QD_CONFIG") or ROOT / "configs" / "base.yaml")
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(p)
    return cfg


def activate_config(path: str | None = None) -> dict:
    """For script entry points: write --config into QD_CONFIG so that directories (paths.train_tag) and child processes use the same config."""
    if path:
        os.environ["QD_CONFIG"] = str(Path(path).resolve())
    return load_config()


def config_digest(cfg: dict) -> str:
    """Covers only the keys that affect results (keys starting with _ are dropped); 12 characters are enough to tell configs apart."""
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    blob = json.dumps(clean, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
