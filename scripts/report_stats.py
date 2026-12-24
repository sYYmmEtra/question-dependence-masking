#!/usr/bin/env python
"""Recompute the result tables of the report from the per-problem outputs: accuracies, truncation and paired tests.

    python scripts/report_stats.py                  # the saved results in results/ (CPU only)
    QD_RUNS=runs python scripts/report_stats.py     # your own runs

With the saved results, every number is also checked against results/reported_table.csv, the table printed in the report's
appendix (its main table is a subset); the exit code is 1 if any cell differs.

Two tests are given: the exact McNemar test used in the report (the two seeds count as independent pairs), and a sign-flip
permutation test clustered by problem (both seeds of a problem flip together), which checks that reusing problems across
seeds does not make the first test too optimistic.
"""
from __future__ import annotations

import csv
import os
import sys
from functools import lru_cache
from math import exp, lgamma, log
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QD_RUNS", str(ROOT / "results"))
os.environ.setdefault("QD_CONFIG", str(ROOT / "configs" / "qwen35_0.8b_4090_teacher.yaml"))

from qdmask import data as qdata  # noqa: E402
from qdmask.paths import runs_dir  # noqa: E402
from qdmask.stats import half_up  # noqa: E402

LIMITS = {"512": ("eval", "gsm8k_test"), "1024": ("eval_gsm8k1024", "gsm8k_test")}
TASKS = {**LIMITS, "math": ("eval", "math500"), "small": ("eval", "smallmath")}
# (condition, name in the report)
ROWS = [
    ("base", "Base model"), ("sft", "Full SFT"), ("dft", "DFT"),
    ("qd10", "QD top 10%"), ("qd20", "QD top 20%"), ("qd50", "QD top 50%"), ("qd80", "QD top 80%"),
    ("rand10", "Random 10%"), ("rand20", "Random 20%"), ("rand50", "Random 50%"), ("rand80", "Random 80%"),
    ("ent10", "Entropy top 10%"), ("ent20", "Entropy top 20%"), ("ent50", "Entropy top 50%"),
    ("qdlow20", "Reverse QD (bottom 20%)"),
    ("qdhard20", "A: QD 20% among p0<0.9"), ("entqd20", "B: QD 20% within entropy top 40%"),
    ("qdkl20", "C: position-level QD (KL) 20%"),
    ("qdw20", "D: all tokens, QD top 20% x2"), ("qdw30", "   QD top 30% x2"), ("qdw50", "   QD top 50% x2"),
    ("entw20", "   entropy top 20% x2"), ("randw20", "   random 20% x2"),
    ("ent50qdw", "E: entropy 50%, QD top 40% of it x2"), ("ent50randw", "   random 40% of it x2"),
    ("ent50entw", "   entropy top 40% of it x2"),
]
PAIRS = [("qd10", "rand10"), ("qd20", "rand20"), ("qd50", "rand50"), ("qd80", "rand80"), ("ent10", "rand10"),
         ("ent20", "rand20"), ("ent50", "rand50"), ("ent20", "qd20"), ("ent50", "qd50"), ("rand50", "sft"), ("ent10", "sft"), ("ent20", "sft"), ("ent50", "sft"),
         ("qdhard20", "qd20"), ("entqd20", "qd20"), ("qdkl20", "qd20"), ("qdhard20", "ent20"), ("entqd20", "ent20"),
         ("qdkl20", "ent20"), ("qdw20", "sft"), ("qdw30", "sft"), ("qdw50", "sft"), ("qdw20", "entw20"), ("qdw20", "randw20"), ("ent50qdw", "sft"),
         ("ent50qdw", "ent50")]
COLUMNS = [("512", "GSM8K-512"), ("delta", "vs SFT"), ("1024", "GSM8K-1024"), ("pass8", "pass@8"), ("math", "MATH-500"),
           ("small", "SmallMath")]


@lru_cache(None)
def outputs(cond: str, seed: int, ev: str, task: str) -> tuple:
    d = runs_dir() / "base" if cond == "base" else runs_dir() / "main" / f"{cond}_s{seed}"
    return tuple(r["outputs"] for r in sorted(qdata.read_jsonl(d / ev / f"{task}.jsonl"), key=lambda r: r["idx"]))


def seeds(cond: str) -> tuple:
    return (0,) if cond == "base" else (0, 1)


def correct(cond: str, key: str) -> np.ndarray:
    """Shape (seeds, problems)."""
    return np.array([[o[0]["correct"] for o in outputs(cond, s, *TASKS[key])] for s in seeds(cond)], float)


def mcnemar(d: np.ndarray) -> float:
    n10, n01 = int((d > 0).sum()), int((d < 0).sum())
    n = n10 + n01
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) - n * log(2))
                            for i in range(min(n10, n01) + 1)))


def clustered(d: np.ndarray, n_perm: int = 20000) -> float:
    s = d.sum(0)
    s = s[s != 0]
    rng, hits = np.random.default_rng(0), 0
    for _ in range(20):
        hits += int((abs(rng.choice([-1.0, 1.0], size=(n_perm // 20, len(s))) @ s) >= abs(s.sum()) - 1e-9).sum())
    return (hits + 1) / (n_perm + 1)


def table_row(c: str) -> dict:
    r = {k: 100 * correct(c, k).mean() for k in TASKS if not (c == "base" and k == "1024")}
    r["pass8"] = 100 * np.mean([any(x["correct"] for x in o) for s in seeds(c) for o in outputs(c, s, "eval", "gsm8k_pass8")])
    if c not in ("base", "sft"):
        r["delta"] = 100 * (correct(c, "512") - correct("sft", "512")).mean()
    return r


def truncated(c: str, key: str) -> float:
    if c == "base" and key == "1024":
        return float("nan")
    return 100 * np.mean([o[0]["finish"] == "length" for s in seeds(c) for o in outputs(c, s, *LIMITS[key])])


def split_gain(c: str) -> tuple[float, float, float]:
    """GSM8K change from 512 to 1,024 tokens, split into problems cut off at 512 and the others, in points; and the share of
    the others (%) whose answer text changed. The 1,024 run generates every answer again, so these are not always identical."""
    pairs = [(a[0], b[0]) for s in seeds(c) for a, b in zip(outputs(c, s, *LIMITS["512"]), outputs(c, s, *LIMITS["1024"]))]
    gain = {cut: sum(int(b["correct"]) - int(a["correct"]) for a, b in pairs if (a["finish"] == "length") == cut) for cut in (True, False)}
    other = [a["text"] != b["text"] for a, b in pairs if a["finish"] != "length"]
    return 100 * gain[True] / len(pairs), 100 * gain[False] / len(pairs), 100 * float(np.mean(other))


def check_reported(vals: dict[str, dict]) -> int:
    """Compare with the numbers printed in the report (one decimal)."""
    bad = cells = 0
    with open(ROOT / "results" / "reported_table.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k, _ in COLUMNS:
                if row[k]:
                    cells += 1
                    if abs(float(row[k]) - vals[row["condition"]][k]) > 0.0501:
                        bad += 1
                        print(f"MISMATCH {row['condition']} {k}: report {row[k]}, recomputed {vals[row['condition']][k]:.3f}")
    print(f"\nChecked {cells} cells against the report's table: {bad} mismatches")
    return bad


def main() -> None:
    vals = {c: table_row(c) for c, _ in ROWS}
    print("Mean of seeds 0 and 1, in %. trunc = GSM8K outputs cut off at the generation limit.\n")
    print(f"{'Condition':37s}" + "".join(f"{h:>11s}" for _, h in COLUMNS) + f"{'trunc-512':>11s}{'trunc-1024':>11s}")
    for c, name in ROWS:
        cells = ["–" if k not in vals[c] else f"{vals[c][k]:+.1f}" if k == "delta" else half_up(vals[c][k]) for k, _ in COLUMNS]
        cells += ["–" if np.isnan(x) else f"{x:.1f}" for x in (truncated(c, "512"), truncated(c, "1024"))]
        print(f"{name:37s}" + "".join(f"{x:>11s}" for x in cells))
    print("\nPaired GSM8K differences in points (McNemar p / permutation p clustered by problem)")
    for a, b in PAIRS:
        out = []
        for k in LIMITS:
            d = correct(a, k) - correct(b, k)
            out.append(f"{k}: {100 * d.mean():+5.1f} ({mcnemar(d):.3f} / {clustered(d):.3f})")
        print(f"{a:>9s} − {b:9s} " + "   ".join(out))
    print("\nGSM8K change from 512 to 1,024 tokens: problems cut off at 512 / other problems (share of these with a new answer text)")
    for c in ("sft", "qd10", "qd20", "rand20", "ent20"):
        cut, rest, new = split_gain(c)
        print(f"{c:>9s}  {cut:+.1f} / {rest:+.1f}  ({new:.0f}%)")
    if runs_dir().resolve() == (ROOT / "results" / "qwen35_4b").resolve():
        sys.exit(1 if check_reported(vals) else 0)


if __name__ == "__main__":
    main()
