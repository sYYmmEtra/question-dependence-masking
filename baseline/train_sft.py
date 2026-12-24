#!/usr/bin/env python
"""Plain LoRA SFT: the baseline trainer, without token selection or weighting.

    python baseline/train_sft.py --seed 0 --lr 1e-4 --out runs/baseline/sft_s0

This is scripts/train.py with the masking removed, so that the two files can be compared (baseline/train.diff).
The full SFT results of the report come from `scripts/train.py --cond sft`; tests/test_baseline.py checks that both
scripts give the same losses and the same LoRA weights.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from qdmask import runinfo  # noqa: E402
from qdmask import data as qdata  # noqa: E402
from qdmask.batching import pad_right  # noqa: E402
from qdmask.config import activate_config, config_digest  # noqa: E402
from qdmask.losses import response_logprobs, response_positions  # noqa: E402
from qdmask.modeling import (  # noqa: E402
    add_lora, backbone, count_params, device_and_dtype, fast_path_status, head_weight_fp32, load_lm, load_tokenizer,
)
from qdmask.paths import model_dir as get_model_dir  # noqa: E402
from qdmask.paths import runs_dir  # noqa: E402


def resolve_lr(args, cfg) -> float:
    if args.lr is not None:
        return args.lr
    if cfg["train"].get("lr") is not None:
        return float(cfg["train"]["lr"])
    chosen = runinfo.read_json(runs_dir() / "sweep" / "chosen_lr.json")
    if chosen is None:
        raise SystemExit("No learning rate: run the sweep first (run_matrix.py --phase sweep) or pass --lr")
    return float(chosen["lr"])


def build_examples(enc, recs):
    out = []
    for r in recs:
        e = enc.encode(r["question"], r["solution"])
        out.append({"idx": r["idx"], "ids": e.prompt_q + e.resp, "P": len(e.prompt_q), "R": len(e.resp)})
    return out


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="run only this many steps (throughput probe / debugging); does not write DONE")
    ap.add_argument("--limit-train", type=int, default=None, help="use only the first N training problems (debugging)")
    ap.add_argument("--micro-batch", type=int, default=None, help="override micro_batch from the config (if memory is short)")
    args = ap.parse_args(argv)

    cfg = activate_config(args.config)
    tcfg = cfg["train"]
    lr = resolve_lr(args, cfg)
    out = args.out
    if (out / "DONE").exists():
        print(f"[train] {out} is complete, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    timer = runinfo.Timer()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True  # affects only the fp32 lm_head (the backbone is bf16); switched off for scoring
    device, dtype = device_and_dtype()
    mdir = get_model_dir(args.model_dir)
    tok = load_tokenizer(mdir)
    enc = qdata.Encoder(tok)
    recs = sorted(qdata.load_train(cfg), key=lambda r: r["idx"])  # the teacher's solutions if data.train_solutions is set
    if args.limit_train:
        recs = recs[: args.limit_train]
    examples = build_examples(enc, recs)

    resp_tokens = sum(e["R"] for e in examples)
    print(f"[train] seed={args.seed} lr={lr:g} problems={len(examples)} response tokens={resp_tokens}")

    model, _ = load_lm(mdir, dtype=dtype, device=device)
    if tcfg["grad_ckpt"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = add_lora(model, tcfg["lora"], args.seed)
    model.train()
    total_params, trainable = count_params(model)
    bb = backbone(model)
    W = head_weight_fp32(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=tcfg["weight_decay"])

    gb = tcfg["global_batch"]
    mb = args.micro_batch or tcfg["micro_batch"]
    steps_per_epoch = math.ceil(len(examples) / gb)
    total_steps = steps_per_epoch * tcfg["epochs"]
    run_steps = min(total_steps, args.max_steps) if args.max_steps else total_steps
    warmup = max(1, math.ceil(tcfg["warmup_ratio"] * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(warmup, total_steps))
    autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    rng = np.random.default_rng(args.seed)  # data order depends only on the seed: with the same seed every condition sees the same problems in the same order
    log_f = open(out / "train_log.jsonl", "w", encoding="utf-8")
    step, seen_tokens = 0, 0
    train_timer = runinfo.Timer()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def reset_acc():
        return {k: 0.0 for k in ("obj", "ce", "ent", "n_all", "gnorm")}

    acc = reset_acc()
    done = False
    for epoch in range(tcfg["epochs"]):
        perm = rng.permutation(len(examples))
        for s in range(steps_per_epoch):
            batch = [examples[i] for i in perm[s * gb : (s + 1) * gb]]
            # Sort the problems of one step by length before cutting micro-batches: far less padding, same gradient (summed over micro-batches)
            batch.sort(key=lambda e: len(e["ids"]))
            denom = float(sum(e["R"] for e in batch))
            step_tokens = 0
            for m0 in range(0, len(batch), mb):
                micro = batch[m0 : m0 + mb]
                ids, attn = pad_right([e["ids"] for e in micro], enc.pad_id, device)
                bidx, tpos = response_positions([e["P"] for e in micro], [e["R"] for e in micro], device)
                with autocast:
                    hidden = bb(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
                lp, ent = response_logprobs(hidden, ids, bidx, tpos, W, with_entropy=True)
                loss = -lp.sum() / denom
                loss.backward()
                with torch.no_grad():
                    ce = -lp.detach()
                    acc["obj"] += float(loss.detach())
                    acc["ce"] += float(ce.sum())
                    acc["ent"] += float(ent.sum())
                    acc["n_all"] += int(ce.numel())
                step_tokens += int(attn.sum())
            gnorm = torch.nn.utils.clip_grad_norm_(params, tcfg["max_grad_norm"])
            acc["gnorm"] += float(gnorm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            seen_tokens += step_tokens
            if step % tcfg["log_every"] == 0 or step == run_steps:
                k = tcfg["log_every"] if step % tcfg["log_every"] == 0 else (step % tcfg["log_every"])
                el = train_timer.seconds()
                row = {
                    "step": step, "epoch": epoch, "lr": sched.get_last_lr()[0],
                    "objective": acc["obj"] / k,
                    "ce": acc["ce"] / max(1, acc["n_all"]),
                    "entropy": acc["ent"] / max(1, acc["n_all"]),
                    "grad_norm": acc["gnorm"] / k,
                    "tokens_per_s": seen_tokens / max(el, 1e-6),
                    "elapsed_s": el,
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None,
                }
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                print(f"[train] step {step}/{run_steps} obj={row['objective']:.4f} ce={row['ce']:.4f} "
                      f"ent={row['entropy']:.3f} tok/s={row['tokens_per_s']:.0f} mem={row['peak_mem_gb']}")
                acc = reset_acc()
            if step >= run_steps:
                done = True
                break
        if done:
            break
    log_f.close()
    train_seconds = train_timer.seconds()

    model.save_pretrained(str(out / "adapter"))
    info = {
        "seed": args.seed, "lr": lr,
        "config_digest": config_digest(cfg), "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "n_examples": len(examples), "response_tokens": resp_tokens,
        "steps": step, "total_steps_planned": total_steps, "steps_per_epoch": steps_per_epoch,
        "micro_batch": mb, "warmup_steps": warmup,
        "params_total": total_params, "params_trainable": trainable,
        "tokens_seen": seen_tokens, "train_seconds": train_seconds, "wall_seconds": timer.seconds(),
        "tokens_per_s": seen_tokens / max(train_seconds, 1e-6),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None,
        "model_dir": str(mdir), "finished": runinfo.now(), "partial": run_steps < total_steps,
        **runinfo.gpu_info(), "versions": runinfo.versions(), "fast_path": fast_path_status(),
    }
    runinfo.write_json(out / "run.json", info)
    if run_steps >= total_steps:
        (out / "DONE").write_text(runinfo.now())
    print(f"[train] finished {step} steps, {train_seconds:.0f} s of training, {info['tokens_per_s']:.0f} tokens/s → {out}")


if __name__ == "__main__":
    main()
