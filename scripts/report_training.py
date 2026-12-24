#!/usr/bin/env python
"""Training dynamics, response length and cost of the main conditions, from the training logs and evaluation records.

    python scripts/report_training.py                  # the saved results in results/ (CPU only, no dependencies beyond numpy)
    QD_RUNS=runs python scripts/report_training.py     # your own runs

Loss and entropy come from train_log.jsonl: means over 10 training steps, measured on the training batches (dropout on).
"start" is steps 1-10, "end" is steps 301-310. The entropy covers all solution tokens, also those left out of the loss.
Response length was measured by the evaluation, that is, before and after training; no checkpoint was evaluated in between.
Cost per point = training time (or peak memory) of one run / GSM8K points gained over the base model at 512 tokens.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QD_RUNS", str(ROOT / "results"))
os.environ.setdefault("QD_CONFIG", str(ROOT / "configs" / "qwen35_0.8b_4090_teacher.yaml"))

from qdmask.paths import runs_dir  # noqa: E402

SEEDS = (0, 1)
ROWS = [("sft", "Full SFT"), ("dft", "DFT"), ("qdw20", "D: QD top 20% x2"), ("qd20", "QD 20%"), ("rand20", "Random 20%"),
        ("ent20", "Entropy 20%"), ("qdlow20", "Reverse QD 20%"), ("qd50", "QD 50%"), ("rand50", "Random 50%"),
        ("ent50", "Entropy 50%")]


def run_dir(cond: str, seed: int) -> Path:
    return runs_dir() / "main" / f"{cond}_s{seed}"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def curves(cond: str, seed: int) -> dict[str, np.ndarray]:
    """Per logged step: loss of the tokens in the loss, of the tokens left out (nan if none), of all tokens, and entropy.

    The log has the first two; "all" weights them by the run's share of tokens in the loss.
    """
    d = run_dir(cond, seed)
    log = [json.loads(x) for x in open(d / "train_log.jsonl", encoding="utf-8")]
    log = [r for r in log if r["step"] % 10 == 0]  # the last line covers only two steps
    kept = np.array([r["ce_selected"] for r in log])
    out = np.array([np.nan if r["ce_unselected"] is None else r["ce_unselected"] for r in log])
    share = read_json(d / "run.json")["loss_token_share"]
    return {"step": np.array([r["step"] for r in log]), "kept": kept, "out": out,
            "all": np.where(np.isnan(out), kept, share * kept + (1 - share) * np.nan_to_num(out)),
            "entropy": np.array([r["entropy"] for r in log])}


def mean_curves(cond: str) -> dict[str, np.ndarray]:
    per = [curves(cond, s) for s in SEEDS]
    return {k: np.mean([p[k] for p in per], axis=0) for k in per[0]}


def metrics(cond: str, seed: int = 0, ev: str = "eval") -> dict:
    return read_json((runs_dir() / "base" if cond == "base" else run_dir(cond, seed)) / ev / "metrics.json")


def length(cond: str, task: str, ev: str = "eval") -> float:
    return float(np.mean([metrics(cond, s, ev)[task]["mean_gen_tokens"] for s in ((0,) if cond == "base" else SEEDS)]))


def main() -> None:
    print("Mean of seeds 0 and 1.\n\nLoss (nats per token) and entropy, start -> end of training")
    print(f"{'':20s}{'tokens in the loss':>20s}{'tokens left out':>20s}{'all tokens':>20s}{'entropy':>20s}")
    spread = 0.0
    for c, name in ROWS:
        m = mean_curves(c)
        a, b = curves(c, 0), curves(c, 1)
        spread = max(spread, *(np.nanmax(abs(a[k] - b[k])) for k in ("all", "entropy")))
        cells = ["–" if np.isnan(m[k][0]) else f"{m[k][0]:.2f} -> {m[k][-1]:.2f}" for k in ("kept", "out", "all", "entropy")]
        print(f"{name:20s}" + "".join(f"{x:>20s}" for x in cells))
    print(f"Largest difference between the two seeds at any logged step (all-token loss, entropy): {spread:.3f}")

    print("\nMean response length in tokens")
    print(f"{'':20s}{'GSM8K-512':>12s}{'GSM8K-1024':>12s}{'MATH-500':>12s}{'SmallMath':>12s}")
    for c, name in [("base", "Before training"), *ROWS]:
        long = "–" if c == "base" else f"{length(c, 'gsm8k_test', 'eval_gsm8k1024'):.0f}"
        print(f"{name:20s}{length(c, 'gsm8k_test'):12.0f}{long:>12s}{length(c, 'math500'):12.0f}{length(c, 'smallmath'):12.0f}")

    print("\nCost of one training run, and per GSM8K point gained over the base model (512 tokens)")
    print(f"{'':20s}{'GPU min':>10s}{'peak GiB':>10s}{'gain':>10s}{'min/point':>12s}{'GiB/point':>12s}")
    base = 100 * metrics("base")["gsm8k_test"]["acc"]
    for c, name in ROWS:
        runs = [read_json(run_dir(c, s) / "run.json") for s in SEEDS]
        minutes = np.mean([r["wall_seconds"] for r in runs]) / 60
        mem = np.mean([r["peak_mem_gb"] or np.nan for r in runs])
        gain = 100 * np.mean([metrics(c, s)["gsm8k_test"]["acc"] for s in SEEDS]) - base
        per = (f"{minutes / gain:.1f}", f"{mem / gain:.1f}") if gain > 0 else ("–", "–")
        print(f"{name:20s}{minutes:10.1f}{mem:10.1f}{gain:+10.1f}{per[0]:>12s}{per[1]:>12s}")
    allr = [read_json(p) for p in sorted((runs_dir() / "main").glob("*_s*/run.json"))]
    w, g = [r["wall_seconds"] / 60 for r in allr], [r["peak_mem_gb"] or np.nan for r in allr]
    print(f"All {len(allr)} runs: {min(w):.1f}-{max(w):.1f} GPU min (mean {np.mean(w):.1f}), peak memory {min(g):.1f}-{max(g):.1f} GiB")


if __name__ == "__main__":
    main()
