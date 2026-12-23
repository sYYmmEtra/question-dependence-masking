"""Load Qwen3.5 (language model only), add LoRA, check the Gated DeltaNet fast path.

The Qwen3.5 weight files use the vision-language format (Qwen3_5ForConditionalGeneration): language-model weights are under
model.language_model.*, the vision encoder under model.visual.*, the multi-token-prediction head under mtp.*.
AutoModelForCausalLM takes the text config, builds Qwen3_5ForCausalLM and drops the vision and MTP weights.
"""
from __future__ import annotations

import importlib
import importlib.util

import torch

DEFAULT_LORA_TARGETS = [
    # Gated Attention layers
    "q_proj", "k_proj", "v_proj", "o_proj",
    # Gated DeltaNet layers
    "in_proj_qkv", "in_proj_z", "out_proj",
    # FFN of every layer
    "gate_proj", "up_proj", "down_proj",
]


def device_and_dtype() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def load_tokenizer(model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model_dir))


def load_lm(model_dir, *, dtype: torch.dtype | None = None, device: torch.device | None = None):
    """Return (model, loading info). Fails if any language-model weight is missing, so no randomly initialised layer can slip in."""
    from transformers import AutoModelForCausalLM

    dev, dt = device_and_dtype()
    model, info = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=dtype or dt, output_loading_info=True
    )
    missing = [k for k in info.get("missing_keys", []) if "lm_head" not in k]
    if missing:
        raise RuntimeError(f"{len(missing)} weights missing, e.g. {missing[:5]}")
    model.to(device or dev)
    return model, info


def unwrap(model):
    """PeftModel -> the CausalLM inside; plain models are returned unchanged."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def backbone(model):
    """The backbone without lm_head (Qwen3_5TextModel). LoRA is inserted in place, so it stays active when calling the backbone."""
    return unwrap(model).model


def head_weight_fp32(model) -> torch.Tensor:
    """An fp32 copy of the lm_head weight (tied to the embeddings and not trained, so one cached copy is enough)."""
    return unwrap(model).get_output_embeddings().weight.detach().float()


def add_lora(model, lora_cfg: dict, seed: int):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)  # the initialisation of LoRA's A matrices depends on the seed
    cfg = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=list(lora_cfg.get("target_modules") or DEFAULT_LORA_TARGETS),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, cfg)
    for p in model.parameters():  # LoRA parameters are stored in fp32; the forward pass runs in bf16 under autocast
        if p.requires_grad:
            p.data = p.data.float()
    return model


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def fast_path_status() -> dict:
    """Two optional acceleration packages for Gated DeltaNet. Without them transformers silently uses plain PyTorch (same result, slower)."""
    out = {}
    try:
        mod = importlib.import_module("fla.ops.gated_delta_rule")
        # fla detects the device through Triton on import; if Triton cannot compile (no gcc / CC) it reports cpu and the kernel is unusable
        out["fla_device"] = importlib.import_module("fla.utils.hardware").device_platform
        out["fla_chunk_gated_delta_rule"] = hasattr(mod, "chunk_gated_delta_rule") and out["fla_device"] == "cuda"
    except Exception as e:  # noqa: BLE001
        out["fla_chunk_gated_delta_rule"] = False
        out["fla_error"] = f"{type(e).__name__}: {e}"[:200]
    out["causal_conv1d"] = importlib.util.find_spec("causal_conv1d") is not None
    return out
