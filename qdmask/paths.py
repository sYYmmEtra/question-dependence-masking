"""All directories of the project. Set them with environment variables (see env.example.sh); the defaults are inside the repository."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    return Path(os.environ.get("QD_DATA") or ROOT / "data")


def train_tag() -> str:
    """Source of the training solutions. Empty string = GSM8K's human-written solutions (first round); otherwise the value of
    data.train_solutions in the current config, e.g. qwen35_4b = solutions written by Qwen3.5-4B (scripts/gen_teacher.py).

    With teacher solutions, scores, results and temporary merged models go into a subdirectory of that name. Otherwise run_matrix
    would treat runs trained on human solutions as finished, and the wrong scores could be used.
    The current config is the QD_CONFIG environment variable (scripts write --config into it via config.activate_config).
    """
    from .config import load_config  # imported here because config imports this module

    return str(load_config().get("data", {}).get("train_solutions") or "")


def _tagged(base: Path) -> Path:
    tag = train_tag()
    return base / tag if tag else base


def runs_dir() -> Path:
    return _tagged(Path(os.environ.get("QD_RUNS") or ROOT / "runs"))


def tmp_dir() -> Path:
    """Temporary merged models; deleted after evaluation."""
    return _tagged(Path(os.environ["QD_TMP"])) if os.environ.get("QD_TMP") else runs_dir() / "_tmp"


def scores_dir() -> Path:
    return _tagged(data_dir() / "scores")


def model_dir(override: str | None = None) -> Path:
    p = override or os.environ.get("QD_MODEL_DIR")
    if not p:
        raise SystemExit("Model directory not set: set QD_MODEL_DIR (see env.example.sh) or pass --model-dir")
    path = Path(p)
    if not (path / "config.json").exists():
        raise SystemExit(f"{path} has no config.json; is the download complete?")
    return path
