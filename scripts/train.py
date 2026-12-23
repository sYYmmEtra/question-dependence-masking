#!/usr/bin/env python
"""Train one LoRA SFT condition. Conditions differ only in which response tokens enter the loss and with what weight.

    python scripts/train.py --cond qd20 --seed 0 --out runs/main/qd20_s0
    python scripts/train.py --cond sft --seed 0 --lr 1e-4 --out runs/sweep/sft_lr1e-4_s0
    python scripts/train.py --cond sft --seed 0 --lr 2e-4 --max-steps 30 --out runs/probe/train   # throughput probe

Output (--out directory):
    adapter/          LoRA weights (peft format)
    train_log.jsonl   one line every log_every steps: loss, cross-entropy of selected / unselected tokens, entropy, throughput, memory
    run.json          settings, token counts, time, GPU, versions
    DONE              written last; training is complete only if it exists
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

from qdmask import conditions, masks, runinfo  # noqa: E402
from qdmask import data as qdata  # noqa: E402
from qdmask.batching import pad_right  # noqa: E402
from qdmask.config import activate_config, config_digest  # noqa: E402
from qdmask.losses import objective, response_logprobs, response_positions  # noqa: E402
from qdmask.modeling import (  # noqa: E402
    add_lora, backbone, count_params, device_and_dtype, fast_path_status, head_weight_fp32, load_lm, load_tokenizer,
)
from qdmask.paths import model_dir as get_model_dir  # noqa: E402
from qdmask.paths import runs_dir, scores_dir  # noqa: E402
from qdmask.scores import ScoreFile  # noqa: E402


def resolve_lr(args, cfg) -> float:
    if args.lr is not None:
        return args.lr
    if cfg["train"].get("lr") is not None:
        return float(cfg["train"]["lr"])
    chosen = runinfo.read_json(runs_dir() / "sweep" / "chosen_lr.json")
    if chosen is None:
        raise SystemExit("No learning rate: run the sweep first (run_matrix.py --phase sweep) or pass --lr")
    return float(chosen["lr"])


def mask_definition(cond) -> str | None:
    """Which QD definition to use, decided by the copy check. Only for conditions that select or weight by QD; others return None."""
    if not ((cond.needs_scores and cond.score == "qd") or cond.boost == "qd"):
        return None
    d = runinfo.read_json(scores_dir() / "copy_check.json")
    if d is None:
        raise SystemExit("No copy-check decision yet: run scripts/copy_check.py first")
    return d["definition"]


def build_examples(enc, recs, cond, sf, definition, seed, keep_tail):
    out = []
    for r in recs:
        e = enc.encode(r["question"], r["solution"])
        tail = masks.tail_flags(e.text, e.offsets) if keep_tail else np.zeros(len(e.resp), dtype=bool)
        s = copy = rng = allow = None
        if cond.needs_scores:
            sc = sf.get(r["idx"])
            if list(sc["resp_ids"]) != e.resp:
                raise SystemExit(f"Tokens of problem {r['idx']} do not match the score file: tokenisation or template changed, score again")
            if cond.score == "kl" and "kl" not in sc:
                raise SystemExit("No position-level QD scores: run scripts/score_kl.py first")
            # The entropy and KL conditions select by their own scores and do not exclude copied tokens
            s = {"qd": sc.get("s"), "ent": sc.get("ent_q"), "kl": sc.get("kl")}[cond.score]
            if definition == "qd_nocopy" and cond.score == "qd":
                copy = masks.copy_flags(r["question"], e.text, e.offsets)
            if cond.within == "unknown":
                allow = np.exp(sc["logp_q"].astype(np.float64)) < conditions.UNKNOWN_P
            elif cond.within == "ent40":
                allow = masks.select(sc["ent_q"], ~tail, ~tail, 0.4, "top")
            elif cond.within is not None:
                raise SystemExit(f"Unknown within={cond.within}")
        if cond.select == "random":
            rng = np.random.default_rng([seed, r["idx"]])  # the random mask is fixed for the whole run, like the QD mask
        m = masks.loss_mask(cond.select, cond.rho, tail=tail, scores=s, copy=copy, rng=rng, allow=allow)
        w = m.astype(np.float32)
        if cond.weight is not None:  # soft weighting: train on everything, up-weight the selected body tokens
            w = np.ones(len(m), dtype=np.float32)
            w[m & ~tail] = cond.weight
        if cond.boost is not None:  # weight part of the hard mask: the count follows the body tokens in the mask; the answer tail keeps weight 1
            kept = m & ~tail
            eligible = kept
            if cond.boost == "qd" and definition == "qd_nocopy":
                eligible = kept & ~masks.copy_flags(r["question"], e.text, e.offsets)
            if cond.boost == "random":
                b = masks.select(None, kept, eligible, cond.boost_rho, "random", np.random.default_rng([seed, r["idx"], 1]))
            else:
                b = masks.select({"qd": sc["s"], "ent": sc["ent_q"]}[cond.boost], kept, eligible, cond.boost_rho, "top")
            w[b] = cond.boost_weight
        out.append({"idx": r["idx"], "ids": e.prompt_q + e.resp, "P": len(e.prompt_q), "R": len(e.resp), "w": w})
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
    ap.add_argument("--cond", required=True, choices=list(conditions.CONDITIONS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="run only this many steps (throughput probe / debugging); does not write DONE DONE")
    ap.add_argument("--limit-train", type=int, default=None, help="use only the first N training problems (debugging)")
    ap.add_argument("--micro-batch", type=int, default=None, help="override micro_batch from the config (if memory is short)")
    args = ap.parse_args(argv)

    cfg = activate_config(args.config)
    tcfg = cfg["train"]
    cond = conditions.get(args.cond)
    lr = resolve_lr(args, cfg)
    definition = mask_definition(cond)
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
    sf = ScoreFile() if cond.needs_scores else None
    examples = build_examples(enc, recs, cond, sf, definition, args.seed, cfg["mask"]["keep_answer_tail"])

    resp_tokens = sum(e["R"] for e in examples)
    loss_tokens = float(sum(e["w"].sum() for e in examples))
    print(f"[train] {cond.name} ({cond.label}) seed={args.seed} lr={lr:g} definition={definition} "
          f"problems={len(examples)} response tokens={resp_tokens} in loss={loss_tokens:.0f} ({loss_tokens / resp_tokens:.1%})")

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
        return {k: 0.0 for k in ("obj", "ce_sel", "n_sel", "ce_unsel", "n_unsel", "ent", "n_all", "gnorm")}

    acc = reset_acc()
    done = False
    for epoch in range(tcfg["epochs"]):
        perm = rng.permutation(len(examples))
        for s in range(steps_per_epoch):
            batch = [examples[i] for i in perm[s * gb : (s + 1) * gb]]
            # Sort the problems of one step by length before cutting micro-batches: far less padding, same gradient (summed over micro-batches)
            batch.sort(key=lambda e: len(e["ids"]))
            denom = float(sum(e["w"].sum() for e in batch))
            step_tokens = 0
            for m0 in range(0, len(batch), mb):
                micro = batch[m0 : m0 + mb]
                ids, attn = pad_right([e["ids"] for e in micro], enc.pad_id, device)
                bidx, tpos = response_positions([e["P"] for e in micro], [e["R"] for e in micro], device)
                w = torch.from_numpy(np.concatenate([e["w"] for e in micro])).to(device)
                with autocast:
                    hidden = bb(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
                lp, ent = response_logprobs(hidden, ids, bidx, tpos, W, with_entropy=True)
                loss = objective(lp, w, cond.loss, denom)
                loss.backward()
                with torch.no_grad():
                    ce = -lp.detach()
                    sel = w > 0
                    acc["obj"] += float(loss.detach())
                    acc["ce_sel"] += float(ce[sel].sum())
                    acc["n_sel"] += int(sel.sum())
                    acc["ce_unsel"] += float(ce[~sel].sum())
                    acc["n_unsel"] += int((~sel).sum())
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
                    "ce_selected": acc["ce_sel"] / max(1, acc["n_sel"]),
                    "ce_unselected": acc["ce_unsel"] / acc["n_unsel"] if acc["n_unsel"] else None,
                    "entropy": acc["ent"] / max(1, acc["n_all"]),
                    "grad_norm": acc["gnorm"] / k,
                    "tokens_per_s": seen_tokens / max(el, 1e-6),
                    "elapsed_s": el,
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None,
                }
                log_f.write(json.dumps(row) + "\n")
                log_f.flush()
                print(f"[train] step {step}/{run_steps} obj={row['objective']:.4f} ce_sel={row['ce_selected']:.4f} "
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
        "cond": cond.name, "label": cond.label, "loss": cond.loss, "select": cond.select, "rho": cond.rho,
        "mask_definition": definition, "seed": args.seed, "lr": lr,
        "config_digest": config_digest(cfg), "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "n_examples": len(examples), "response_tokens": resp_tokens, "loss_tokens": loss_tokens,
        "loss_token_share": loss_tokens / resp_tokens,
        "steps": step, "total_steps_planned": total_steps, "steps_per_epoch": steps_per_epoch,
        "micro_batch": mb, "warmup_steps": warmup,
        "params_total": total_params, "params_trainable": trainable,
        "tokens_seen": seen_tokens, "train_seconds": train_seconds, "wall_seconds": timer.seconds(),
        "tokens_per_s": seen_tokens / max(train_seconds, 1e-6),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None,
        "score_file_created": sf.meta.get("created") if sf else None,
        "model_dir": str(mdir), "finished": runinfo.now(), "partial": run_steps < total_steps,
        **runinfo.gpu_info(), "versions": runinfo.versions(), "fast_path": fast_path_status(),
    }
    runinfo.write_json(out / "run.json", info)
    if run_steps >= total_steps:
        (out / "DONE").write_text(runinfo.now())
    print(f"[train] finished {step} steps, {train_seconds:.0f} s of training, {info['tokens_per_s']:.0f} tokens/s → {out}")


if __name__ == "__main__":
    main()
