#!/usr/bin/env python
"""Copy check: before training, see whether the tokens with the highest QD are mostly copied from the question, and fix the definition.

Needs only the tokenizer and the score file, no GPU. The rule was written into the config (mask.copy_threshold) before seeing results:

    C = share of copied tokens among the QD top 20% of body tokens (pooled over the first copy_check_n training problems)
    C >= copy_threshold  ->  use the fallback qd_nocopy: exclude copied tokens, then select by QD
    otherwise            ->  use the plain definition qd

The decision goes to data/scores/copy_check.json and applies to every QD condition.
An existing decision is not overwritten (unless --force): it is made once and not revised after seeing training results.

Also reports diagnostics: base rate of copied tokens, position of selected tokens, overlap with the entropy mask, most selected tokens,
and token-level scores for the first training problem.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from qdmask import data as qdata  # noqa: E402
from qdmask import masks, runinfo  # noqa: E402
from qdmask.config import activate_config  # noqa: E402
from qdmask.modeling import load_tokenizer  # noqa: E402
from qdmask.paths import model_dir as get_model_dir  # noqa: E402
from qdmask.paths import runs_dir, scores_dir  # noqa: E402
from qdmask.scores import ScoreFile  # noqa: E402

EXAMPLE_IDX = 0  # first problem of the GSM8K training set


def analyse(tok, enc, recs, sf, rho):
    tot = Counter()
    picked_tokens = Counter()
    for r in recs:
        e = enc.encode(r["question"], r["solution"])
        sc = sf.get(r["idx"])
        if list(sc["resp_ids"]) != e.resp:
            raise SystemExit(f"Tokens of problem {r['idx']} do not match the score file: tokenisation or template changed, score again")
        tail = masks.tail_flags(e.text, e.offsets)
        body = ~tail
        copy = masks.copy_flags(r["question"], e.text, e.offsets)
        sel = masks.select(sc["s"], body, body, rho, "top")
        sel_nc = masks.select(sc["s"], body, body & ~copy, rho, "top")
        sel_ent = masks.select(sc["ent_q"], body, body, rho, "top")
        nb = int(body.sum())
        k = masks.n_keep(nb, rho)
        pos = np.cumsum(body) - 1  # position within the body
        early = body & (pos < max(1, int(np.ceil(0.1 * nb))))
        tot["body"] += nb
        tot["body_copy"] += int((body & copy).sum())
        tot["sel"] += int(sel.sum())
        tot["sel_copy"] += int((sel & copy).sum())
        tot["sel_early"] += int((sel & early).sum())
        tot["sel_nc_early"] += int((sel_nc & early).sum())
        tot["sel_nc"] += int(sel_nc.sum())
        tot["ent_overlap"] += int((sel & sel_ent).sum())
        tot["nc_overlap"] += int((sel & sel_nc).sum())
        tot["short_eligible"] += int((body & ~copy).sum() < k)
        tot["n"] += 1
        for i in np.flatnonzero(sel):
            picked_tokens[tok.decode([e.resp[i]])] += 1
    return tot, picked_tokens


def example_table(tok, enc, rec, sf) -> str:
    e = enc.encode(rec["question"], rec["solution"])
    sc = sf.get(rec["idx"])
    tail = masks.tail_flags(e.text, e.offsets)
    body = ~tail
    copy = masks.copy_flags(rec["question"], e.text, e.offsets)
    s20 = masks.select(sc["s"], body, body, 0.2, "top")
    s50 = masks.select(sc["s"], body, body, 0.5, "top")
    lines = [
        f"Question: {rec['question']}",
        "",
        "| # | token | s_t | log p (with question) | log p (without) | copied | tail | top 20% | top 50% |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, t in enumerate(e.resp):
        lines.append(
            f"| {i} | `{tok.decode([t])!r}` | {sc['s'][i]:.2f} | {sc['logp_q'][i]:.2f} | {sc['logp_0'][i]:.2f} | "
            f"{'✓' if copy[i] else ''} | {'✓' if tail[i] else ''} | {'✓' if s20[i] else ''} | {'✓' if s50[i] else ''} |"
        )
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="overwrite an existing decision (only if training has really not started)")
    args = ap.parse_args(argv)
    cfg = activate_config(args.config)
    mcfg = cfg["mask"]
    decision_path = scores_dir() / "copy_check.json"
    if decision_path.exists() and not args.force:
        print(f"[copy] already decided in {decision_path}: {json.loads(decision_path.read_text())['definition']}; not overwritten")
        return

    tok = load_tokenizer(get_model_dir(args.model_dir))
    enc = qdata.Encoder(tok)
    sf = ScoreFile()
    train = sorted(qdata.load_train(cfg), key=lambda r: r["idx"])
    recs = [r for r in train if r["idx"] in sf][: mcfg["copy_check_n"]]
    if len(recs) < mcfg["copy_check_n"]:
        raise SystemExit(f"The score file has only {len(recs)} training problems, fewer than {mcfg['copy_check_n']}")

    tot, picked = analyse(tok, enc, recs, sf, 0.2)
    C = tot["sel_copy"] / tot["sel"]
    B = tot["body_copy"] / tot["body"]
    P = tot["sel_early"] / tot["sel"]
    P_nc = tot["sel_nc_early"] / max(1, tot["sel_nc"])
    ent_ov = tot["ent_overlap"] / tot["sel"]
    nc_ov = tot["nc_overlap"] / tot["sel"]
    use_fallback = C >= mcfg["copy_threshold"]
    definition = "qd_nocopy" if use_fallback else "qd"

    result = {
        "definition": definition,
        "rule": f"C >= {mcfg['copy_threshold']}: use qd_nocopy",
        "C_copy_share_in_top20": round(C, 4),
        "B_copy_share_in_body": round(B, 4),
        "P_top20_in_first_10pct": round(P, 4),
        "P_nocopy_top20_in_first_10pct": round(P_nc, 4),
        "overlap_with_entropy_top20": round(ent_ov, 4),
        "overlap_qd_vs_nocopy_top20": round(nc_ov, 4),
        "examples_with_too_few_noncopy_tokens": tot["short_eligible"],
        "n_problems": tot["n"],
        "problem_idx_range": [recs[0]["idx"], recs[-1]["idx"]],
        "created": runinfo.now(),
        "score_file_meta_created": sf.meta.get("created"),
    }
    runinfo.write_json(decision_path, result)

    out_dir = runs_dir() / "copy_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    ex = next((r for r in qdata.read_jsonl(qdata.processed_path("gsm8k_train.jsonl")) if r["idx"] == EXAMPLE_IDX), None)
    report = [
        "# Copy check",
        "",
        f"- Problems: {tot['n']} (the {tot['n']} training problems with the smallest indices, {recs[0]['idx']}–{recs[-1]['idx']})",
        f"- **C** share of copied tokens in the QD top 20%: **{C:.1%}** (threshold {mcfg['copy_threshold']:.0%})",
        f"- **B** share of copied tokens among all body tokens: {B:.1%}",
        f"- **P** share of selected tokens in the first 10% of each solution: {P:.1%} (plain) / {P_nc:.1%} (fallback); about 10% if uniform",
        f"- Overlap with the entropy top 20%: {ent_ov:.1%}; about 20% if random",
        f"- Overlap between plain and fallback selection: {nc_ov:.1%}",
        f"- Solutions with fewer than k non-copied tokens: {tot['short_eligible']}",
        "",
        f"**Decision: {definition}** ({'C reaches the threshold: exclude copied tokens, then select by QD' if use_fallback else 'C is below the threshold: plain definition'})",
        "",
        "## Most selected tokens (QD top 20%)",
        "",
        "| token | count |",
        "|---|---|",
        *[f"| `{t!r}` | {c} |" for t, c in picked.most_common(30)],
        "",
        "## Token-level scores of the first GSM8K training problem",
        "",
        example_table(tok, enc, ex, sf) if ex and ex["idx"] in sf else "(problem 0 is not in the score file)",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[copy] report {out_dir / 'report.md'}; decision {decision_path}")


if __name__ == "__main__":
    main()
