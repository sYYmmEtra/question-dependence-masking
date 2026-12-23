#!/usr/bin/env python
"""Score every response token of the GSM8K training problems for question dependence with the frozen base model. Run once.

    s_t = log p0(y_t | x, y_<t) - log p0(y_t | y_<t)

The second term uses the same chat template with the question left empty. Both are single teacher-forced forward passes.
The backbone runs in bf16 (as in training); lm_head runs in fp32 with TF32 off, to reduce rounding error in the log-probabilities.

    python scripts/score_tokens.py               # all training problems
    python scripts/score_tokens.py --limit 64    # debugging
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from qdmask import data as qdata  # noqa: E402
from qdmask import runinfo, scores  # noqa: E402
from qdmask.batching import length_batches, pad_right  # noqa: E402
from qdmask.config import activate_config  # noqa: E402
from qdmask.losses import response_logprobs, response_positions  # noqa: E402
from qdmask.modeling import backbone, fast_path_status, head_weight_fp32, load_lm, load_tokenizer  # noqa: E402
from qdmask.paths import model_dir as get_model_dir  # noqa: E402


def file_sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None


@torch.inference_mode()
def run_pass(model, W, examples, which: str, pad_id: int, batch_tokens: int, with_entropy: bool, logit_chunk: int = 8192):
    """which = "q" (with question) or "0" (without). Returns {idx: (logp, ent)}.

    logit_chunk: positions per block of logits (fp32, 248k vocabulary; 8192 positions take about 8 GB). Affects memory only.
    """
    bb = backbone(model)
    device = W.device
    prompts = [e["prompt_q"] if which == "q" else e["prompt_0"] for e in examples]
    seqs = [p + e["resp"] for p, e in zip(prompts, examples)]
    out = {}
    for b in length_batches([len(s) for s in seqs], batch_tokens):
        ids, mask = pad_right([seqs[i] for i in b], pad_id, device)
        hidden = bb(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        P = [len(prompts[i]) for i in b]
        R = [len(examples[i]["resp"]) for i in b]
        bidx, tpos = response_positions(P, R, device)
        lp, ent = response_logprobs(hidden, ids, bidx, tpos, W, with_entropy=with_entropy, chunk=logit_chunk)
        lp = lp.cpu().numpy()
        ent = ent.cpu().numpy() if ent is not None else None
        start = 0
        for i, r in zip(b, R):
            out[examples[i]["idx"]] = (lp[start : start + r], None if ent is None else ent[start : start + r])
            start += r
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force", action="store_true", help="score again and overwrite (not after training has started: bf16 recomputation can swap tokens near ties)")
    args = ap.parse_args(argv)
    cfg = activate_config(args.config)
    mdir = get_model_dir(args.model_dir)
    out_path = args.out or scores.default_path()
    if out_path.exists() and not args.force and not args.limit:
        print(f"[score] {out_path} already exists, skipping (scored once; use --force to redo it)")
        return
    timer = runinfo.Timer()

    tok = load_tokenizer(mdir)
    enc = qdata.Encoder(tok)
    if qdata.train_solutions_tag(cfg):
        recs = qdata.load_train(cfg)  # teacher solutions: training part only (the development set is never trained on)
    else:
        recs = qdata.read_jsonl(qdata.processed_path("gsm8k_train.jsonl"))  # human solutions: all 7473 problems, as in the first round
    if args.limit:
        recs = recs[: args.limit]
    examples = []
    for r in recs:
        e = enc.encode(r["question"], r["solution"])
        examples.append({"idx": r["idx"], "prompt_q": e.prompt_q, "prompt_0": e.prompt_0, "resp": e.resp})

    torch.backends.cuda.matmul.allow_tf32 = False
    model, _ = load_lm(mdir)
    model.eval()
    W = head_weight_fp32(model)
    bt = cfg["score"]["batch_tokens"]
    chunk = cfg["score"].get("logit_chunk", 8192)
    q = run_pass(model, W, examples, "q", enc.pad_id, bt, with_entropy=True, logit_chunk=chunk)
    z = run_pass(model, W, examples, "0", enc.pad_id, bt, with_entropy=False, logit_chunk=chunk)

    rows = []
    for e in examples:
        lp_q, ent_q = q[e["idx"]]
        lp_0, _ = z[e["idx"]]
        if not (np.isfinite(lp_q).all() and np.isfinite(lp_0).all()):
            raise RuntimeError(f"Non-finite values for problem {e['idx']}")
        rows.append({"idx": e["idx"], "resp_ids": e["resp"], "logp_q": lp_q, "logp_0": lp_0, "ent_q": ent_q})

    s_all = np.concatenate([r["logp_q"] - r["logp_0"] for r in rows])
    n_tok = int(sum(len(e["resp"]) for e in examples))
    meta = {
        "created": runinfo.now(),
        "model_dir": str(mdir),
        "model_config_sha": file_sha(Path(mdir) / "config.json"),
        "tokenizer_sha": file_sha(Path(mdir) / "tokenizer.json"),
        "train_solutions": qdata.train_solutions_tag(cfg) or "gsm8k_human",
        "solutions_sha": file_sha(qdata.teacher_path(qdata.train_solutions_tag(cfg)) if qdata.train_solutions_tag(cfg)
                                  else qdata.processed_path("gsm8k_train.jsonl")),
        "template_with_question": enc.template_q_example,
        "template_without_question": qdata.render_prompt(tok, ""),
        "n_examples": len(rows),
        "n_response_tokens": n_tok,
        "prompt_tokens_q": int(sum(len(e["prompt_q"]) for e in examples)),
        "s_mean": float(s_all.mean()),
        "s_quantiles": {str(p): float(np.quantile(s_all, p)) for p in (0.05, 0.2, 0.5, 0.8, 0.95)},
        "share_s_negative": float((s_all < 0).mean()),
        "body_dtype": str(next(model.parameters()).dtype),
        "head_dtype": "float32 (TF32 off)",
        "seconds": timer.seconds(),
        **runinfo.gpu_info(),
        "versions": runinfo.versions(),
        "fast_path": fast_path_status(),
    }
    scores.save(out_path, rows, meta)
    print(f"[score] {len(rows)} problems, {n_tok} response tokens, {meta['seconds']} s → {out_path}")
    print(f"[score] s_t mean {meta['s_mean']:.3f}; quantiles {meta['s_quantiles']}; share negative {meta['share_s_negative']:.3f}")


if __name__ == "__main__":
    main()
