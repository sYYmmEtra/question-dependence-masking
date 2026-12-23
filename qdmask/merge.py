"""Merge LoRA into the original weight files. The output directory has exactly the base model's format, so vLLM loads it as usual.

This does not go through transformers: it reads the adapter's A and B matrices, computes W + scale * B @ A in fp32, converts back
to bf16 and writes under the original key names (model.language_model.*). Vision encoder, MTP head and other files are copied.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def adapter_deltas(adapter_dir: Path) -> dict[str, torch.Tensor]:
    """{module prefix in the adapter: delta W in fp32}."""
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if cfg.get("use_dora"):
        raise NotImplementedError("DoRA is not supported")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / (math.sqrt(r) if cfg.get("use_rslora") else r)
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    deltas = {}
    for key in sd:
        if not key.endswith(".lora_A.weight"):
            continue
        prefix = key[: -len(".lora_A.weight")]
        A = sd[key].float()
        B = sd[prefix + ".lora_B.weight"].float()
        deltas[prefix] = (B @ A) * scale
    if not deltas:
        raise ValueError(f"{adapter_dir} has no LoRA weights")
    return deltas


def candidate_keys(prefix: str) -> list[str]:
    """Adapter prefix base_model.model.model.layers.0.mlp.down_proj -> possible key names in the base weight files."""
    k = prefix.removeprefix("base_model.model.")
    if k.startswith("model.language_model."):
        return [k + ".weight"]
    if k.startswith("model."):
        rest = k[len("model.") :]
        return ["model.language_model." + rest + ".weight", k + ".weight"]
    return [k + ".weight"]


def _shards(base_dir: Path) -> tuple[list[str], dict | None]:
    idx = base_dir / "model.safetensors.index.json"
    if idx.exists():
        index = json.loads(idx.read_text())
        return sorted(set(index["weight_map"].values())), index
    return ["model.safetensors"], None


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path) -> dict:
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    deltas = adapter_deltas(adapter_dir)
    shards, _ = _shards(base_dir)

    # First find the base-weight key of every delta
    all_keys = {}
    for shard in shards:
        with safe_open(str(base_dir / shard), framework="pt") as f:
            for k in f.keys():
                all_keys[k] = shard
    target = {}
    for prefix in deltas:
        hits = [k for k in candidate_keys(prefix) if k in all_keys]
        if len(hits) != 1:
            raise KeyError(f"{prefix} has no unique match in the base weights (candidates {candidate_keys(prefix)})")
        target[hits[0]] = prefix

    out_dir.mkdir(parents=True, exist_ok=True)
    for p in base_dir.iterdir():  # config, tokenizer and other files are copied as they are
        if p.is_file() and not p.name.endswith(".safetensors") and not p.name.startswith("."):
            shutil.copy2(p, out_dir / p.name)

    merged = 0
    for shard in shards:
        sd = load_file(str(base_dir / shard))
        with safe_open(str(base_dir / shard), framework="pt") as f:
            meta = f.metadata() or {"format": "pt"}
        for key, prefix in target.items():
            if all_keys[key] != shard:
                continue
            w = sd[key]
            d = deltas[prefix]
            if d.shape != w.shape:
                raise ValueError(f"{key}: delta {tuple(d.shape)} and weight {tuple(w.shape)} have different shapes")
            sd[key] = (w.float() + d).to(w.dtype)
            merged += 1
        save_file(sd, str(out_dir / shard), metadata=meta)
    if merged != len(deltas):
        raise RuntimeError(f"Merged only {merged}/{len(deltas)} LoRA modules")
    return {"merged_modules": merged, "shards": shards}
