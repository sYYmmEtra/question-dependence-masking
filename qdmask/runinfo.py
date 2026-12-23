"""Record time, GPU and library versions of every step. The compute budget is summed from these records."""
from __future__ import annotations

import json
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

PACKAGES = ("torch", "transformers", "peft", "vllm", "flash-linear-attention", "causal-conv1d", "math-verify")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def gpu_info() -> dict:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"gpu": None}
        free, total = torch.cuda.mem_get_info()
        return {
            "gpu": torch.cuda.get_device_name(0),
            "gpu_mem_total_gb": round(total / 2**30, 1),
            "gpu_mem_free_gb_at_start": round(free / 2**30, 1),
        }
    except Exception as e:  # noqa: BLE001
        return {"gpu": None, "gpu_error": str(e)[:200]}


def read_json(path: Path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def seconds(self) -> float:
        return round(time.time() - self.t0, 1)
