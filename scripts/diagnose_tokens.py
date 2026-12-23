#!/usr/bin/env python
"""Which tokens does each selection rule pick? Reads the score files only; no training, no GPU.

    python scripts/diagnose_tokens.py --config configs/qwen35_0.8b_4090_teacher.yaml     # first 1,500 training problems

Needs the tokenizer (QD_MODEL_DIR), data/processed and the scores from score_tokens.py and score_kl.py.
Prints, for the body tokens picked by each rule: mean base-model loss, entropy and QD, the share already predicted (p > 0.9),
containing digits, being the result of an equation, operators, copied from the question, and the position in the solution.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdmask import data as qdata  # noqa: E402
from qdmask import masks  # noqa: E402
from qdmask.conditions import UNKNOWN_P  # noqa: E402
from qdmask.config import activate_config  # noqa: E402
from qdmask.modeling import load_tokenizer  # noqa: E402
from qdmask.paths import model_dir as get_model_dir  # noqa: E402
from qdmask.scores import ScoreFile  # noqa: E402

OPS = set("+-*/×÷=")
COLUMNS = ["loss", "entropy", "QD", "p>0.9", "digit", "eq. result", "operator", "copied", "position", "first 10%"]


def after_equals(text: str, a: int) -> bool:
    """Does the number containing the character at a directly follow "=" (the result of an equation)?"""
    j = a
    while j > 0 and text[j - 1] in "0123456789.,":
        j -= 1
    k = j - 1
    while k >= 0 and text[k] in " $":
        k -= 1
    return k >= 0 and text[k] == "="


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--n", type=int, default=1500, help="number of training problems (smallest indices first)")
    args = ap.parse_args(argv)
    cfg = activate_config(args.config)
    enc = qdata.Encoder(load_tokenizer(get_model_dir(args.model_dir)))
    sf = ScoreFile()
    recs = sorted(qdata.load_train(cfg), key=lambda r: r["idx"])[: args.n]

    feats: dict[str, list] = {}
    pooled = {k: [] for k in ("QD", "entropy", "loss", "KL")}
    overlap = np.zeros(2)
    for r in recs:
        e = enc.encode(r["question"], r["solution"])
        sc = sf.get(r["idx"])
        if list(sc["resp_ids"]) != e.resp:
            raise SystemExit(f"Tokens of problem {r['idx']} do not match the score file")
        tail = masks.tail_flags(e.text, e.offsets)
        body = ~tail
        s, ent, nll = sc["s"].astype(float), sc["ent_q"].astype(float), -sc["logp_q"].astype(float)
        copy = masks.copy_flags(r["question"], e.text, e.offsets)
        toks = [e.text[a:b] for a, b in e.offsets]
        digit = np.array([bool(re.search(r"\d", t)) for t in toks])
        eqres = np.array([d and after_equals(e.text, a) for d, (a, _) in zip(digit, e.offsets)])
        op = np.array([any(c in OPS for c in t) for t in toks])
        bidx = np.flatnonzero(body)
        relpos = np.zeros(len(toks))
        relpos[bidx] = np.arange(len(bidx)) / max(1, len(bidx))

        def pick(mode, rho, **kw):
            return masks.loss_mask(mode, rho, tail=tail, **kw) & body

        sel = {
            "all body tokens": body,
            "QD top 20%": pick("top", 0.2, scores=s),
            "entropy top 20%": pick("top", 0.2, scores=ent),
            "random 20%": pick("random", 0.2, rng=np.random.default_rng([0, r["idx"]])),
            "QD lowest 20%": pick("bottom", 0.2, scores=s),
            "A: QD 20%, p<0.9": pick("top", 0.2, scores=s, allow=np.exp(-nll) < UNKNOWN_P),
            "B: QD in ent. 40%": pick("top", 0.2, scores=s, allow=masks.select(sc["ent_q"], body, body, 0.4, "top")),
            "entropy top 10%": pick("top", 0.1, scores=ent),
            "entropy top 50%": pick("top", 0.5, scores=ent),
        }
        if "kl" in sc:
            sel["C: KL top 20%"] = pick("top", 0.2, scores=sc["kl"].astype(float))
            pooled["KL"].append(sc["kl"].astype(float)[body])
        for g, m in sel.items():
            feats.setdefault(g, []).append(np.stack(
                [nll[m], ent[m], s[m], np.exp(-nll[m]) > 0.9, digit[m], eqres[m], op[m], copy[m], relpos[m], relpos[m] < 0.1], 1))
        q, h = sel["QD top 20%"], sel["entropy top 20%"]
        overlap += (q & h).sum(), q.sum()
        for k, v in (("QD", s), ("entropy", ent), ("loss", nll)):
            pooled[k].append(v[body])

    print(f"{len(recs)} problems")
    print(f"{'rule':20s}" + "".join(f"{c:>11s}" for c in COLUMNS))
    for g, xs in feats.items():
        v = np.concatenate(xs).mean(0)
        print(f"{g:20s}" + "".join(f"{x:11.2f}" if i < 3 or i == 8 else f"{100 * x:10.0f}%" for i, x in enumerate(v)))
    print(f"Overlap of QD top 20% and entropy top 20%: {overlap[0] / overlap[1]:.1%}")
    P = {k: np.concatenate(v) for k, v in pooled.items() if v}
    pairs = [("QD", "entropy"), ("QD", "loss"), ("entropy", "loss")] + ([("KL", "QD"), ("KL", "entropy"), ("KL", "loss")] if "KL" in P else [])
    print("Rank correlations: " + ", ".join(f"{a}–{b} {spearman(P[a], P[b]):.2f}" for a, b in pairs))


if __name__ == "__main__":
    main()
