#!/usr/bin/env python
"""Position-level QD (used by condition qdkl20):

    kl_t = KL( p0(· | x, y_<t) || p0(· | y_<t) )

QD looks only at the probability of the token that was written; this measures how much the question changes the whole prediction there.
Same frozen base model, template and precision as score_tokens.py (backbone bf16, lm_head fp32, TF32 off).
Saved as train_kl.npz next to the score file (same idx, offsets, resp_ids); the score file itself is not changed.

    python scripts/score_kl.py --config configs/qwen35_0.8b_4090_teacher.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from qdmask import data as qdata  # noqa: E402
from qdmask import runinfo, scores  # noqa: E402
from qdmask.batching import length_batches, pad_right  # noqa: E402
from qdmask.config import activate_config  # noqa: E402
from qdmask.losses import response_positions  # noqa: E402
from qdmask.modeling import backbone, head_weight_fp32, load_lm, load_tokenizer  # noqa: E402
from qdmask.paths import model_dir as get_model_dir  # noqa: E402


@torch.inference_mode()
def kl_pass(model, W, examples, pad_id: int, batch_tokens: int, chunk: int) -> dict[int, np.ndarray]:
    """One forward pass with and one without the question; take hidden states at response positions and compute the KL block by block."""
    bb = backbone(model)
    out = {}
    lens = [len(e["prompt_q"]) + len(e["resp"]) for e in examples]
    for b in length_batches(lens, batch_tokens):
        R = [len(examples[i]["resp"]) for i in b]
        hs = {}
        for key in ("prompt_q", "prompt_0"):
            prompts = [examples[i][key] for i in b]
            ids, mask = pad_right([p + examples[i]["resp"] for p, i in zip(prompts, b)], pad_id, W.device)
            hidden = bb(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            bidx, tpos = response_positions([len(p) for p in prompts], R, W.device)
            hs[key] = hidden[bidx, tpos - 1]
            del hidden
        kls = []
        with torch.autocast(device_type=W.device.type, enabled=False):
            for s in range(0, hs["prompt_q"].shape[0], chunk):
                lq = torch.log_softmax(F.linear(hs["prompt_q"][s : s + chunk].float(), W), dim=-1)
                l0 = torch.log_softmax(F.linear(hs["prompt_0"][s : s + chunk].float(), W), dim=-1)
                kls.append((lq.exp() * (lq - l0)).sum(-1))
                del lq, l0
        kl = torch.cat(kls).clamp_min(0.0).cpu().numpy()  # rounding can give values such as -1e-7
        start = 0
        for i, r in zip(b, R):
            out[examples[i]["idx"]] = kl[start : start + r]
            start += r
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = activate_config(args.config)
    sf = scores.ScoreFile()  # aligned problem by problem with the score file
    out_path = scores.kl_path(sf.path)
    if out_path.exists() and not args.force:
        print(f"[kl] {out_path} already exists, skipping")
        return
    timer = runinfo.Timer()
    mdir = get_model_dir(args.model_dir)
    tok = load_tokenizer(mdir)
    enc = qdata.Encoder(tok)
    recs = {r["idx"]: r for r in (qdata.load_train(cfg) if qdata.train_solutions_tag(cfg)
                                  else qdata.read_jsonl(qdata.processed_path("gsm8k_train.jsonl")))}
    examples = []
    for idx in sf.idx:
        r = recs[int(idx)]
        e = enc.encode(r["question"], r["solution"])
        if list(sf.get(int(idx))["resp_ids"]) != e.resp:
            raise SystemExit(f"Tokens of problem {idx} do not match the score file")
        examples.append({"idx": int(idx), "prompt_q": e.prompt_q, "prompt_0": e.prompt_0, "resp": e.resp})

    torch.backends.cuda.matmul.allow_tf32 = False
    model, _ = load_lm(mdir)
    model.eval()
    W = head_weight_fp32(model)
    chunk = max(256, cfg["score"].get("logit_chunk", 8192) // 2)  # two sets of logits at once, so half the block size
    kl = kl_pass(model, W, examples, enc.pad_id, cfg["score"]["batch_tokens"], chunk)
    allv = np.concatenate([kl[e["idx"]] for e in examples])
    if not np.isfinite(allv).all():
        raise RuntimeError("Non-finite KL values")
    lens = np.array([len(e["resp"]) for e in examples], dtype=np.int64)
    np.savez(out_path, idx=sf.idx, offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
             resp_ids=sf.resp_ids, kl=allv.astype(np.float32))
    meta = {"created": runinfo.now(), "model_dir": str(mdir), "score_file": str(sf.path),
            "n_examples": len(examples), "n_response_tokens": int(lens.sum()), "kl_mean": float(allv.mean()),
            "kl_quantiles": {str(p): float(np.quantile(allv, p)) for p in (0.2, 0.5, 0.8, 0.95)},
            "seconds": timer.seconds(), **runinfo.gpu_info()}
    runinfo.write_json(scores.meta_path(out_path), meta)
    print(f"[kl] {len(examples)} problems, {lens.sum()} response tokens, {meta['seconds']} s → {out_path}")
    print(f"[kl] mean {meta['kl_mean']:.3f}; quantiles {meta['kl_quantiles']}")


if __name__ == "__main__":
    main()
