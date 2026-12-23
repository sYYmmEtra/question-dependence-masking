#!/usr/bin/env python
"""Merge the LoRA of one run into the base weights, giving a directory vLLM can load (same format as the base model).

    python scripts/merge_lora.py --run runs/main/qd20_s0 --out $QD_TMP/merged/qd20_s0 [--verify]

--verify: compare token log-probabilities on 8 training problems between base model + LoRA (peft) and the merged model.
Merged weights are rounded back to bf16, so small gaps are expected; it fails if the mean gap exceeds 0.05 or a quarter of LoRA's own effect.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdmask import merge, runinfo  # noqa: E402
from qdmask.paths import model_dir as get_model_dir  # noqa: E402


def verify(base_dir: Path, adapter_dir: Path, merged_dir: Path, n: int = 8) -> dict:
    import torch
    from peft import PeftModel

    from qdmask import data as qdata
    from qdmask.batching import pad_right
    from qdmask.losses import response_logprobs, response_positions
    from qdmask.modeling import backbone, head_weight_fp32, load_lm, load_tokenizer

    tok = load_tokenizer(base_dir)
    enc = qdata.Encoder(tok)
    recs = sorted(qdata.load_split("train"), key=lambda r: r["idx"])[:n]
    encs = [enc.encode(r["question"], r["solution"]) for r in recs]
    seqs = [e.prompt_q + e.resp for e in encs]

    @torch.inference_mode()
    def logprobs(model):
        W = head_weight_fp32(model)
        ids, attn = pad_right(seqs, enc.pad_id, W.device)
        hidden = backbone(model)(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
        bidx, tpos = response_positions([len(e.prompt_q) for e in encs], [len(e.resp) for e in encs], W.device)
        return response_logprobs(hidden, ids, bidx, tpos, W, with_entropy=False)[0].float().cpu()

    base, _ = load_lm(base_dir)
    lp_base = logprobs(base)
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    lp_peft = logprobs(peft_model)
    del peft_model, base
    merged, _ = load_lm(merged_dir)
    lp_merged = logprobs(merged)
    diff = (lp_peft - lp_merged).abs()
    res = {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "lora_effect_mean_abs": float((lp_peft - lp_base).abs().mean()),
    }
    # A wrong merge (key mismatch, wrong scale) gives a gap as large as LoRA's own effect; bf16 rounding is far smaller
    if res["mean_abs_diff"] > 0.05 or res["mean_abs_diff"] > 0.25 * res["lora_effect_mean_abs"]:
        raise RuntimeError(f"Merged model and peft model differ too much: {res}")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="training output directory (contains adapter/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--record", type=Path, default=None, help="where to write the merge record; default <run>/merge.json (re-evaluation uses another path so the record is not overwritten)")
    args = ap.parse_args(argv)
    base_dir = get_model_dir(args.model_dir)
    adapter = args.run / "adapter"
    if not (args.run / "DONE").exists():
        print(f"[merge] note: {args.run} has no DONE (training incomplete, or a throughput probe)")
    timer = runinfo.Timer()
    if args.out.exists():
        shutil.rmtree(args.out)
    info = merge.merge(base_dir, adapter, args.out)
    info["merge_seconds"] = timer.seconds()
    if args.verify:
        info["verify"] = verify(base_dir, adapter, args.out)
    info["verify_seconds"] = round(timer.seconds() - info["merge_seconds"], 1)
    info["created"] = runinfo.now()
    runinfo.write_json(args.record or args.run / "merge.json", info)
    print(f"[merge] merged {info['merged_modules']} modules in {info['merge_seconds']} s → {args.out}")
    if "verify" in info:
        print(f"[merge] check: {info['verify']}")


if __name__ == "__main__":
    main()
