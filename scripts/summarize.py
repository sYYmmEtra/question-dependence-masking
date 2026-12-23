#!/usr/bin/env python
"""Summarise the results: main table, paired tests, error types, compute. Writes runs/summary.md and runs/summary.json.

    python scripts/summarize.py
    python scripts/summarize.py --seeds 0,1     # these seeds only; writes runs/summary_s01.md / .json and leaves summary.md alone

One row per condition: GSM8K test accuracy per seed and mean, difference to full SFT, McNemar p (paired within seeds, pairs of
all seeds pooled), pass@8, MATH-500, SmallMath, share of arithmetic errors, share of tokens in the loss.
Models re-evaluated with run_matrix --phase long get a second table (runs/main/<name>/eval_gsm8k<N>/).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdmask import conditions, runinfo, stats  # noqa: E402
from qdmask import data as qdata  # noqa: E402
from qdmask.config import load_config  # noqa: E402
from qdmask.paths import runs_dir  # noqa: E402


def correctness(eval_dir: Path, task: str = "gsm8k_test") -> dict[int, bool] | None:
    p = eval_dir / f"{task}.jsonl"
    if qdata.find_jsonl(p) is None:
        return None
    return {r["idx"]: r["outputs"][0]["correct"] for r in qdata.read_jsonl(p)}


def eval_hours(metrics: dict | None) -> float:
    if not metrics:
        return 0.0
    s = metrics.get("_load_seconds", 0) + sum(v["seconds"] for k, v in metrics.items() if not k.startswith("_"))
    return s / 3600


def run_hours(run_dir: Path) -> dict:
    run = runinfo.read_json(run_dir / "run.json") or {}
    mj = runinfo.read_json(run_dir / "merge.json") or {}
    em = runinfo.read_json(run_dir / "eval" / "metrics.json")
    return {
        "train": run.get("train_seconds", 0) / 3600,
        "merge": (mj.get("merge_seconds", 0) + mj.get("verify_seconds", 0)) / 3600,
        "eval": eval_hours(em),
    }


def first_outputs(p: Path) -> dict[int, dict] | None:
    return {r["idx"]: r["outputs"][0] for r in qdata.read_jsonl(p)} if qdata.find_jsonl(p) else None


def long_eval(R: Path, names, seeds) -> dict:
    """Results with the higher generation limit: {N: {condition: {...}}}, compared problem by problem with the original limit."""
    found: dict[int, dict] = {}
    for name in names:
        for s in seeds:
            d = R / "main" / f"{name}_s{s}"
            short = first_outputs(d / "eval" / "gsm8k_test.jsonl")
            for e in sorted(d.glob("eval_gsm8k*")):
                n = e.name[len("eval_gsm8k"):]
                long_ = first_outputs(e / "gsm8k_test.jsonl") if n.isdigit() else None
                if short and long_:
                    found.setdefault(int(n), {}).setdefault(name, {})[s] = (short, long_)
    res: dict[int, dict] = {}
    for n, per in sorted(found.items()):
        sft = per.get("sft", {})
        for name, by_seed in per.items():
            ss = sorted(by_seed)
            acc = lambda rows: sum(o["correct"] for o in rows.values()) / len(rows)  # noqa: E731
            trunc = lambda rows: sum(o["finish"] == "length" for o in rows.values()) / len(rows)  # noqa: E731
            cut = [(by_seed[s][1][i]["correct"]) for s in ss for i, o in by_seed[s][0].items() if o["finish"] == "length"]
            common = [s for s in ss if s in sft and name != "sft"]
            xa, xb = [], []
            for s in common:
                ids = sorted(by_seed[s][1])
                xa += [sft[s][1][i]["correct"] for i in ids]
                xb += [by_seed[s][1][i]["correct"] for i in ids]
            res.setdefault(n, {})[name] = {
                "seeds": ss,
                "acc_short": sum(acc(by_seed[s][0]) for s in ss) / len(ss),
                "trunc_short": sum(trunc(by_seed[s][0]) for s in ss) / len(ss),
                "acc_long": sum(acc(by_seed[s][1]) for s in ss) / len(ss),
                "trunc_long": sum(trunc(by_seed[s][1]) for s in ss) / len(ss),
                "n_cut_short": len(cut),
                "cut_then_correct": sum(cut) / len(cut) if cut else None,
                "delta_vs_sft_long": (sum(xb) - sum(xa)) / len(xa) if xa else None,
                "mcnemar_vs_sft_long": stats.mcnemar_exact(xa, xb) if xa else None,
                "delta_seeds": common,
            }
    return res


def fmt(x, pct=True, digits=1):
    if x is None:
        return "–"
    return f"{100 * x:.{digits}f}" if pct else f"{x:.{digits}f}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=None,
                    help="summarise only these seeds (comma-separated) into summary_s<seeds>.md / .json; default: all seeds on disk, into summary.md summary.md")
    args = ap.parse_args(argv)
    cfg = load_config()
    R = runs_dir()
    only = sorted({int(x) for x in args.seeds.split(",")}) if args.seeds else None
    stem = "summary" if only is None else "summary_s" + "".join(map(str, only))
    # Also include conditions and seeds outside the config that were run with run_matrix --only / --seeds (so the config digest stays the same)
    found = [d.name.rsplit("_s", 1) for d in (R / "main").glob("*_s*") if (d / "DONE").exists()] if (R / "main").exists() else []
    found = [(c, int(x)) for c, x in found if x.isdigit() and c in conditions.CONDITIONS and (only is None or int(x) in only)]
    seeds = only if only is not None else sorted(set(cfg["main"]["seeds"]) | {x for _, x in found})
    names = list(cfg["main"]["conditions"]) + [c for c in conditions.CONDITIONS
                                                 if c not in cfg["main"]["conditions"] and any(c == f for f, _ in found)]
    out = {"conditions": {}, "warnings": []}

    digests, gpus = set(), set()
    sft_correct = {s: correctness(R / "main" / f"sft_s{s}" / "eval") for s in seeds}
    for name in names:
        cond = conditions.get(name)
        per_seed = {}
        for s in seeds:
            d = R / "main" / f"{name}_s{s}"
            m = runinfo.read_json(d / "eval" / "metrics.json")
            run = runinfo.read_json(d / "run.json")
            if not m or not run:
                continue
            digests.add(run["config_digest"])
            gpus.add(run.get("gpu"))
            per_seed[s] = {"metrics": m, "run": run, "correct": correctness(d / "eval"), "hours": run_hours(d)}
        if not per_seed:
            continue
        accs = [v["metrics"]["gsm8k_test"]["acc"] for v in per_seed.values() if "gsm8k_test" in v["metrics"]]
        pairs_a, pairs_b = [], []
        for s, v in per_seed.items():
            base = sft_correct.get(s)
            if base and v["correct"] and name != "sft":
                ids = sorted(base)
                pairs_a += [base[i] for i in ids]
                pairs_b += [v["correct"][i] for i in ids]
        mc = stats.mcnemar_exact(pairs_a, pairs_b) if pairs_a else None
        errs = Counter()
        for v in per_seed.values():
            errs.update(v["metrics"].get("gsm8k_test", {}).get("error_split", {}))
        wrong = sum(c for k, c in errs.items() if k != "correct")

        def mean_of(task, key):
            xs = [v["metrics"][task][key] for v in per_seed.values() if task in v["metrics"]]
            return sum(xs) / len(xs) if xs else None

        out["conditions"][name] = {
            "label": cond.label,
            "seeds": sorted(per_seed),
            "gsm8k_acc": {str(s): v["metrics"].get("gsm8k_test", {}).get("acc") for s, v in per_seed.items()},
            "gsm8k_acc_mean": sum(accs) / len(accs) if accs else None,
            "mcnemar_vs_sft": mc,
            "pass8_mean": mean_of("gsm8k_pass8", "pass@k"),
            "pass1_mean": mean_of("gsm8k_pass8", "pass@1"),
            "maj8_mean": mean_of("gsm8k_pass8", "maj@k"),
            "math500_mean": mean_of("math500", "acc"),
            "smallmath_mean": mean_of("smallmath", "acc"),
            "format_ok_mean": mean_of("gsm8k_test", "format_ok"),
            "mean_gen_tokens": mean_of("gsm8k_test", "mean_gen_tokens"),
            "error_split": dict(errs),
            "arith_share_of_wrong": errs["arithmetic"] / wrong if wrong else None,
            "setup_share_of_wrong": errs["setup"] / wrong if wrong else None,
            "loss_token_share": per_seed[min(per_seed)]["run"]["loss_token_share"],
            "mask_definition": per_seed[min(per_seed)]["run"].get("mask_definition"),
            "hours": {k: sum(v["hours"][k] for v in per_seed.values()) for k in ("train", "merge", "eval")},
        }
    if len(digests) > 1:
        out["warnings"].append(f"The training runs use {len(digests)} different configs (config_digest {sorted(digests)}) and cannot be compared directly")
    if len(gpus) > 1:
        out["warnings"].append(f"The training runs used different GPUs: {sorted(str(g) for g in gpus)}")

    # "vs SFT" uses only seeds that both sides have (as in the McNemar pairs), not SFT's mean over extra seeds
    sft_acc = out["conditions"].get("sft", {}).get("gsm8k_acc", {})
    for name, c in out["conditions"].items():
        common = [s for s, a in c["gsm8k_acc"].items() if a is not None and sft_acc.get(s) is not None]
        c["gsm8k_delta_vs_sft"] = (
            None if name == "sft" or not common else sum(c["gsm8k_acc"][s] - sft_acc[s] for s in common) / len(common)
        )
        c["delta_seeds"] = [int(s) for s in common]

    base_m = runinfo.read_json(R / "base" / "eval" / "metrics.json")

    # Compute
    hours = {"probe": 0.0, "base": eval_hours(base_m), "sweep": 0.0, "main": 0.0}
    for d in sorted((R / "sweep").glob("sft_lr*")) if (R / "sweep").exists() else []:
        hours["sweep"] += sum(run_hours(d).values())
    for d in sorted((R / "main").glob("*_s*")) if (R / "main").exists() else []:
        hours["main"] += sum(run_hours(d).values())
    if (R / "probe" / "train").exists():
        hours["probe"] += sum(run_hours(R / "probe" / "train").values())
    long_dirs = sorted((R / "main").glob("*_s*/eval_gsm8k*")) if (R / "main").exists() else []
    if long_dirs:  # re-evaluation with the higher limit (merge + evaluation; merge records are in their own directories)
        hours["long"] = sum(eval_hours(runinfo.read_json(e / "metrics.json")) + sum(
            (runinfo.read_json(e / "merge.json") or {}).get(k, 0) for k in ("merge_seconds", "verify_seconds")) / 3600
            for e in long_dirs)
    out["gpu_hours"] = hours
    out["gpu_hours_total"] = sum(hours.values())
    est = runinfo.read_json(R / "probe" / "estimate.json")
    out["gpu_hours_estimate"] = est["hours_by_phase"] if est else None

    lines = ["# Results", "", f"Generated: {runinfo.now()}", ""]
    if only is not None:
        lines += [f"Only seeds {', '.join(map(str, only))} (--seeds). The compute table covers all training runs regardless of seed.", ""]
    for w in out["warnings"]:
        lines += [f"> ⚠️ {w}", ""]
    lines += [
        "## Main table (GSM8K test set, 1319 problems, greedy decoding)",
        "",
        "| Condition | Tokens in loss | " + " | ".join(f"Seed {s}" for s in seeds)
        + " | Mean | vs SFT | McNemar p | pass@8 | MATH-500 | SmallMath | Arithmetic errors / wrong |",
        "|---" * (9 + len(seeds)) + "|",
    ]
    if base_m and "gsm8k_test" in base_m:
        lines.append("| Base model (untrained) | – | " + " | ".join("–" for _ in seeds)
                     + f" | {fmt(base_m['gsm8k_test']['acc'])} | – | – | {fmt(base_m.get('gsm8k_pass8', {}).get('pass@k'))}"
                     f" | {fmt(base_m.get('math500', {}).get('acc'))} | {fmt(base_m.get('smallmath', {}).get('acc'))} | – |")
    for name, c in out["conditions"].items():
        delta = c["gsm8k_delta_vs_sft"]
        p = c["mcnemar_vs_sft"]["p_value"] if c["mcnemar_vs_sft"] else None
        lines.append(
            f"| {c['label']} | {fmt(c['loss_token_share'], digits=0)}% | "
            + " | ".join(fmt(c["gsm8k_acc"].get(str(s))) for s in seeds)
            + f" | {fmt(c['gsm8k_acc_mean'])} | {'' if delta is None else f'{100 * delta:+.1f}'} | "
            f"{'' if p is None else f'{p:.3f}'} | {fmt(c['pass8_mean'])} | {fmt(c['math500_mean'])} | {fmt(c['smallmath_mean'])} | "
            f"{fmt(c['arith_share_of_wrong'])}% |"
        )
    if len(seeds) > 2:
        lines += ["", "\"vs SFT\" and McNemar p use only seeds that both the condition and SFT have (paired within seeds), so they can differ from the difference of the means."]
    trio = [out["conditions"].get(k, {}).get("gsm8k_acc_mean") for k in ("qd20", "rand20", "qdlow20")]
    if all(t is not None for t in trio):
        lines += ["", "At 20% (QD top / random / QD lowest): " + " / ".join(fmt(v) for v in trio)
                  + " (the standard error of one seed is about 1.3 points; do not read much into gaps below 3 points)"]
    C = out["conditions"]
    curve = [(r, C.get(f"qd{r}"), C.get(f"rand{r}"), C.get(f"ent{r}")) for r in (10, 20, 50, 80)]
    if sum(1 for _, q, x, _ in curve if q and x) >= 3:
        def trio(c):
            return "–" if not c else f"{fmt(c['gsm8k_acc_mean'])} / {fmt(c['math500_mean'])} / {fmt(c['smallmath_mean'])}"

        lines += ["", "## Budget curve (mean GSM8K test / MATH-500 / SmallMath)", "",
                  "| Budget | QD top | Random | Entropy top | QD − random (GSM8K) |", "|---|---|---|---|---|"]
        for r, q, x, h in curve:
            if not (q and x):
                continue
            d = None if q["gsm8k_acc_mean"] is None or x["gsm8k_acc_mean"] is None else q["gsm8k_acc_mean"] - x["gsm8k_acc_mean"]
            lines.append(f"| {r}% | {trio(q)} | {trio(x)} | {trio(h)} | {'' if d is None else f'{100 * d:+.1f}'} |")
    out["long_eval"] = {str(n): v for n, v in long_eval(R, list(out["conditions"]), seeds).items()}
    short_n = cfg["eval"]["gsm8k_max_tokens"]
    for n, per in out["long_eval"].items():
        lines += ["", f"## GSM8K generation limit {short_n} → {n} tokens (same models, no retraining)", "",
                  f"| Condition | Seeds | {short_n}: accuracy | {short_n}: truncated | {n}: accuracy | {n}: truncated | "
                  f"Truncated at {short_n}, correct at {n} | {n}: vs SFT | McNemar p |",
                  "|---" * 9 + "|"]
        for name, v in per.items():
            mc = v["mcnemar_vs_sft_long"]
            d = v["delta_vs_sft_long"]
            pv = "" if mc is None else f"{mc['p_value']:.3f}"
            lines.append(
                f"| {out['conditions'][name]['label']} | {','.join(map(str, v['seeds']))} | {fmt(v['acc_short'])} | "
                f"{fmt(v['trunc_short'])}% | {fmt(v['acc_long'])} | {fmt(v['trunc_long'])}% | "
                f"{fmt(v['cut_then_correct'])}% (of {v['n_cut_short']}) | {'' if d is None else f'{100 * d:+.1f}'} | "
                f"{pv} |")
    defs = {c["mask_definition"] for c in out["conditions"].values() if c.get("mask_definition")}
    if defs:
        lines += ["", f"QD definition used: {', '.join(sorted(defs))}"]
    lines += [
        "",
        "## Compute (GPU hours)",
        "",
        "| Phase | Actual | Estimate (from probe) |",
        "|---|---|---|",
        *[f"| {k} | {v:.2f} | {fmt((out['gpu_hours_estimate'] or {}).get(k), pct=False, digits=1)} |" for k, v in hours.items()],
        f"| Total | {out['gpu_hours_total']:.2f} | |",
        "",
    ]
    out["seeds"] = seeds
    (R / f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
    runinfo.write_json(R / f"{stem}.json", out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
