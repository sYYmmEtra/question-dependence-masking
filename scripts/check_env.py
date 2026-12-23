#!/usr/bin/env python
"""Environment check: run once after installation and download; start experiments only if every item passes. Writes runs/env_check.json.

    python scripts/check_env.py              # everything (with vLLM, about 3-5 minutes)
    python scripts/check_env.py --skip-vllm  # training side only

Items:
  1. Versions and GPU (and whether another process already holds GPU memory)
  2. Tokenizer and chat template (prompts with and without the question)
  3. Loading the language model only: no missing weights, parameter count within model.text_params of the config
  4. Gated DeltaNet fast path (fla); without it training is slower but gives the same result
  5. Right padding: response log-probabilities agree between a single problem and a batch
  6. One LoRA training step: forward + backward of a micro-batch, with peak memory and speed
  7. vLLM: load the base model and generate greedily for 4 problems
"""
from __future__ import annotations

import argparse
import gc
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdmask import data as qdata  # noqa: E402
from qdmask import runinfo  # noqa: E402
from qdmask.config import load_config  # noqa: E402
from qdmask.paths import model_dir as get_model_dir  # noqa: E402
from qdmask.paths import runs_dir  # noqa: E402

SAMPLE = [
    ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
     "How many clips did Natalia sell altogether in April and May?",
     "Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether in April and May.\n#### 72"),
    ("Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
     "Weng earns 12/60 = $0.2 per minute.\nWorking 50 minutes, she earned 0.2 x 50 = $10.\n#### 10"),
]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--skip-vllm", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    results: dict[str, dict] = {}

    def check(name):
        def deco(fn):
            try:
                detail = fn() or {}
                results[name] = {"ok": detail.pop("_ok", True), **detail}
            except Exception as e:  # noqa: BLE001
                results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
            mark = "PASS" if results[name]["ok"] else "FAIL"
            shown = {k: v for k, v in results[name].items() if k not in ("ok", "trace")}
            print(f"{mark}  {name:22s} {shown}", flush=True)
            return fn
        return deco

    import torch

    mdir = get_model_dir(args.model_dir)
    state = {}

    @check("1 versions_gpu")
    def _():
        info = {**runinfo.versions(), **runinfo.gpu_info()}
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["other_procs_gb"] = round((total - free) / 2**30, 1)
            info["_ok"] = info["other_procs_gb"] < 2
            if not info["_ok"]:
                info["hint"] = "GPU memory is in use by another process; stop it first"
        else:
            info["_ok"] = False
        return info

    @check("2 tokenizer_template")
    def _():
        from qdmask.modeling import load_tokenizer

        tok = load_tokenizer(mdir)
        enc = qdata.Encoder(tok)
        state["tok"], state["enc"] = tok, enc
        p0 = qdata.render_prompt(tok, "")
        expect = "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        e = enc.encode(*SAMPLE[0])
        joint = tok(qdata.render_prompt(tok, SAMPLE[0][0]) + SAMPLE[0][1], add_special_tokens=False)["input_ids"]
        return {"_ok": p0 == expect and joint == e.prompt_q + e.resp[:-1], "prompt_without_question": p0,
                "end_id": enc.end_id, "stop_ids": enc.stop_ids(), "resp_tokens": len(e.resp)}

    @check("3 load_text_model")
    def _():
        from qdmask.modeling import count_params, load_lm

        model, info = load_lm(mdir)
        state["model"] = model
        total, _ = count_params(model)
        unexpected = info.get("unexpected_keys", [])
        odd = [k for k in unexpected if not (k.startswith("mtp.") or "visual" in k)]
        lo, hi = cfg.get("model", {}).get("text_params", [1.5e9, 2.3e9])  # the default is the range for the 2B model
        return {"_ok": not odd and lo < total < hi, "params": total, "class": type(model).__name__,
                "dtype": str(next(model.parameters()).dtype), "unexpected_non_vision": odd[:5]}

    @check("4 fast_path")
    def _():
        from qdmask.modeling import fast_path_status

        st = fast_path_status()
        if st.get("fla_device") not in (None, "cuda"):
            # fla is installed but detected a non-CUDA device: transformers would still call it and training could go wrong
            st["_ok"] = False
            st["hint"] = "CC is not set or gcc is missing: Triton needs a C compiler (see env.example.sh)"
        elif not st["fla_chunk_gated_delta_rule"]:
            st["note"] = "fla is not installed: plain PyTorch is used, same result, training 2-3 times slower"
        return st

    @check("5 right_padding")
    def _():
        from qdmask.batching import pad_right
        from qdmask.losses import response_logprobs, response_positions
        from qdmask.modeling import backbone, head_weight_fp32

        model, enc = state["model"], state["enc"]
        W = head_weight_fp32(model)
        encs = [enc.encode(q, a) for q, a in SAMPLE]

        @torch.inference_mode()
        def lp(items):
            seqs = [e.prompt_q + e.resp for e in items]
            ids, attn = pad_right(seqs, enc.pad_id, W.device)
            h = backbone(model)(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
            b, t = response_positions([len(e.prompt_q) for e in items], [len(e.resp) for e in items], W.device)
            return response_logprobs(h, ids, b, t, W, with_entropy=False)[0].float().cpu()

        short = min(encs, key=lambda e: len(e.prompt_q) + len(e.resp))
        alone = lp([short])
        batched = lp(encs)
        k = encs.index(short)
        start = sum(len(e.resp) for e in encs[:k])
        diff = (alone - batched[start : start + len(short.resp)]).abs()
        return {"_ok": float(diff.max()) < 0.1, "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
                "mean_logp_alone": float(alone.mean())}

    @check("6 lora_train_step")
    def _():
        from qdmask.batching import pad_right
        from qdmask.losses import objective, response_logprobs, response_positions
        from qdmask.modeling import add_lora, backbone, head_weight_fp32

        model, enc = state["model"], state["enc"]
        model = add_lora(model, cfg["train"]["lora"], 0)
        model.train()
        mb = cfg["train"]["micro_batch"]
        try:
            # Take the mb longest problems: training sorts by length before cutting micro-batches, so this is the worst case
            recs = sorted(qdata.load_train(cfg), key=lambda r: len(r["question"]) + len(r["solution"]))[-mb:]
            items = [enc.encode(r["question"], r["solution"]) for r in recs]
        except (FileNotFoundError, SystemExit):
            items = [enc.encode(*SAMPLE[i % 2]) for i in range(mb)]
        W = head_weight_fp32(model)
        ids, attn = pad_right([e.prompt_q + e.resp for e in items], enc.pad_id, W.device)
        b, t = response_positions([len(e.prompt_q) for e in items], [len(e.resp) for e in items], W.device)
        torch.cuda.reset_peak_memory_stats()
        timer = runinfo.Timer()
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = backbone(model)(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
            lp, _ = response_logprobs(h, ids, b, t, W, with_entropy=True)
            loss = objective(lp, torch.ones_like(lp), "ce", lp.numel())
            loss.backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        secs = timer.seconds() / 3
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        state["model"] = None
        del model
        return {"micro_batch": mb, "tokens": int(attn.sum()), "sec_per_microbatch": secs,
                "tokens_per_s": int(attn.sum()) / max(secs, 1e-6), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                "lora_params": trainable, "loss": float(loss)}

    state.pop("model", None)
    gc.collect()
    torch.cuda.empty_cache()

    if not args.skip_vllm:
        @check("7 vllm_generate")
        def _():
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from evaluate import VllmEngine

            enc = state["enc"]
            eng = VllmEngine(mdir, cfg["eval"], enc.stop_ids())
            try:
                recs = qdata.load_split("test")[:4]
                qs = [r["question"] for r in recs]
            except FileNotFoundError:
                qs = [q for q, _ in SAMPLE]
            outs = eng.generate([enc.prompt_ids(q) for q in qs], n=1, temperature=0.0, top_p=1.0, max_tokens=256, seed=0)
            texts = [o[0]["text"] for o in outs]
            return {"_ok": all(t.strip() for t in texts), "samples": [t[:160] for t in texts]}

    n_ok = sum(r["ok"] for r in results.values())
    runinfo.write_json(runs_dir() / "env_check.json", {"created": runinfo.now(), "model_dir": str(mdir), **results})
    print(f"\nENV CHECK: {n_ok}/{len(results)} passed → {runs_dir() / 'env_check.json'}")


if __name__ == "__main__":
    main()
