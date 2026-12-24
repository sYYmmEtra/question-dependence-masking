#!/usr/bin/env python
"""Figures of the report, computed from the per-problem outputs and training logs of seeds 0 and 1. Writes figures/*.pdf.

    python scripts/report_figures.py                # the saved results in results/
    QD_RUNS=runs python scripts/report_figures.py   # your own runs

Needs matplotlib. QD = purple circles, random = orange squares, entropy = teal triangles.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QD_RUNS", str(ROOT / "results"))
os.environ.setdefault("QD_CONFIG", str(ROOT / "configs" / "qwen35_0.8b_4090_teacher.yaml"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from qdmask import data as qdata  # noqa: E402
from qdmask.paths import runs_dir  # noqa: E402
from report_training import mean_curves  # noqa: E402

SEEDS = (0, 1)
LIMITS = (("eval", "512"), ("eval_gsm8k1024", "1,024"))
OUT = ROOT / "figures"
C = {"qd": "#7030a0", "rand": "#d9700a", "ent": "#2a9d8f", "none": "#8c8c8c"}
M = {"qd": "o", "rand": "s", "ent": "^", "none": "D"}
INK, INK2, GRID, AXIS = "#191919", "#555555", "#e7e7e7", "#c2c2c2"
W = 5.5  # text width of the report, in inches

plt.rcParams.update({
    "font.family": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.linewidth": 0.6, "grid.linewidth": 0.5, "axes.titlepad": 5, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
    "text.color": INK, "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linestyle": "-", "axes.axisbelow": True, "axes.titlelocation": "left", "xtick.major.size": 0, "ytick.major.size": 0,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})


def rows(cond: str, seed: int, evdir: str) -> dict[int, dict]:
    return {r["idx"]: r["outputs"][0] for r in qdata.read_jsonl(runs_dir() / "main" / f"{cond}_s{seed}" / evdir / "gsm8k_test.jsonl")}


def correct(cond: str, evdir: str) -> np.ndarray:
    """Right / wrong per problem, both seeds concatenated in a fixed problem order."""
    out = []
    for s in SEEDS:
        r = rows(cond, s, evdir)
        out += [r[i]["correct"] for i in sorted(r)]
    return np.array(out, dtype=float)


def acc_by_seed(cond: str, evdir: str) -> list[float]:
    return [100 * np.mean([o["correct"] for o in rows(cond, s, evdir).values()]) for s in SEEDS]


def trunc(cond: str, evdir: str) -> float:
    return 100 * np.mean([np.mean([o["finish"] == "length" for o in rows(cond, s, evdir).values()]) for s in SEEDS])


def paired_delta(a: str, b: str, evdir: str) -> tuple[float, float]:
    """Accuracy difference a − b in points and half the width of its 95% interval (paired by problem and seed, normal approximation)."""
    d = correct(a, evdir) - correct(b, evdir)
    return 100 * d.mean(), 100 * 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[fig] {OUT / name}.pdf")


def fig_budget() -> None:
    series = {"ent": [(10, "ent10"), (20, "ent20"), (50, "ent50")],
              "rand": [(r, f"rand{r}") for r in (10, 20, 50, 80)], "qd": [(r, f"qd{r}") for r in (10, 20, 50, 80)]}
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.85), sharey=True)
    for ax, (evdir, lim) in zip(axes, LIMITS):
        for key, pts in series.items():
            x = [p[0] for p in pts]
            per = [acc_by_seed(c, evdir) for _, c in pts]
            y = [np.mean(p) for p in per]
            for xi, p in zip(x, per):
                ax.plot([xi, xi], [min(p), max(p)], color=C[key], lw=1.0, zorder=2)
            ax.plot(x, y, color=C[key], lw=1.5, zorder=3)
            ax.plot(x, y, ls="none", marker=M[key], ms=5.5, mfc=C[key], mec="white", mew=0.8, zorder=4)
        sft = np.mean(acc_by_seed("sft", evdir))
        ax.axhline(sft, color=INK2, lw=0.9, ls=(0, (5, 3)), zorder=1.5)
        ax.text(86.5, sft, f"{sft:.1f}", ha="left", va="center", color=INK2, clip_on=False)
        ax.set_title(f"{lim}-token limit ({'planned' if evdir == 'eval' else 'follow-up'})")
        ax.set_xlim(5, 85)
        ax.set_xticks([10, 20, 50, 80])
        ax.set_xlabel(r"Solution tokens kept, $\rho$ (%)")
    axes[0].set_ylim(46, 72)
    axes[0].set_ylabel("GSM8K accuracy (%)")
    h = [Line2D([], [], color=C[k], lw=1.5, marker=M[k], ms=5.5, mec="white", mew=0.8, label=n)
         for k, n in (("ent", "Entropy"), ("rand", "Random"), ("qd", "QD (ours)"))]
    h.append(Line2D([], [], color=INK2, lw=0.9, ls=(0, (5, 3)), label="Full SFT"))
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.97), handlelength=1.8)
    fig.subplots_adjust(wspace=0.2)
    save(fig, "budget")


def fig_diagnosis() -> None:
    """Left: share of tokens picked at 20% that are already predicted / copied (scripts/diagnose_tokens.py). Right: truncation."""
    share = {"qd": (39, 36), "ent": (0, 11), "rand": (59, 22)}
    name = {"qd": "QD", "ent": "Entropy", "rand": "Random"}
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.75), gridspec_kw={"width_ratios": [1, 1, 1.75]})
    for j, (ax, title, allv) in enumerate(zip(axes, ("Already predicted\n($p_0>0.9$), % of picks",
                                                    "Copied from the\nquestion, % of picks"), (60, 23))):
        for y, k in zip((2, 1, 0), ("qd", "ent", "rand")):
            v = share[k][j]
            ax.barh(y, v, height=0.5, color=C[k], zorder=3)
            ax.text(v + 2, y, f"{v}", va="center", ha="left", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
        ax.plot([allv, allv], [-0.4, 2.4], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=4)
        ax.text(allv, -0.52, f"all tokens: {allv}", ha="center", va="top", color=INK2, fontsize=7.5)
        ax.set(xlim=(0, 82), ylim=(-1.05, 2.5), xticks=[])
        ax.set_yticks((2, 1, 0), [name[k] for k in ("qd", "ent", "rand")] if j == 0 else ["", "", ""])
        ax.grid(False)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_title(title)
    ax = axes[2]
    rows = [("sft", "none", "Full SFT"), ("qd10", "qd", "QD 10%"), ("qd20", "qd", "QD 20%"), ("qd50", "qd", "QD 50%"),
            ("qd80", "qd", "QD 80%"), ("rand20", "rand", "Random 20%"), ("ent20", "ent", "Entropy 20%")]
    for y, (c, k, _) in zip(range(len(rows))[::-1], rows):
        a, b = trunc(c, "eval"), trunc(c, "eval_gsm8k1024")
        ax.plot([b, a], [y, y], color=C[k], lw=1.4, alpha=0.45, zorder=2)
        ax.plot(b, y, marker=M[k], ms=5, mfc="white", mec=C[k], mew=1.1, ls="none", zorder=4)
        ax.plot(a, y, marker=M[k], ms=5.5, mfc=C[k], mec="white", mew=0.6, ls="none", zorder=5)
        ax.text(a + 1.3, y, f"{a:.0f}", va="center", ha="left")
    ax.set_yticks(range(len(rows))[::-1], [r[2] for r in rows])
    ax.set_xlim(0, 42)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_title("GSM8K answers cut off at the\ngeneration limit (%)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    h = [Line2D([], [], marker="o", ms=5.5, mfc=INK2, mec="white", mew=0.6, ls="none", label="512"),
         Line2D([], [], marker="o", ms=5, mfc="white", mec=INK2, mew=1.1, ls="none", label="1,024")]
    ax.legend(handles=h, loc="lower right", frameon=False, handletextpad=0.1, borderpad=0, labelspacing=0.25)
    fig.subplots_adjust(wspace=0.12)
    p = ax.get_position()
    ax.set_position([p.x0 + 0.085, p.y0, p.width - 0.085, p.height])
    save(fig, "diagnosis")


def fig_weighting() -> None:
    rows = [("head", "All tokens trained, ×2 on:"), ("qdw20", "qd", "QD top 20% (D)"), ("qdw30", "qd", "QD top 30%"),
            ("qdw50", "qd", "QD top 50%"), ("entw20", "ent", "Entropy top 20%"), ("randw20", "rand", "Random 20%"),
            ("head", "Entropy top 50% trained, ×2 on:"), ("ent50", "none", "nothing"), ("ent50qdw", "qd", "QD top 40% (E)"),
            ("ent50entw", "ent", "Entropy top 40%"), ("ent50randw", "rand", "Random 40%")]
    fig, axes = plt.subplots(1, 2, figsize=(4.0, 2.3), sharey=True)
    n = len(rows)
    for ax, (evdir, lim) in zip(axes, LIMITS):
        for i, r in enumerate(rows):
            y = n - i
            if r[0] == "head":
                if ax is axes[0]:
                    ax.text(-0.03, y, r[1], transform=ax.get_yaxis_transform(), ha="right", va="center", fontweight="bold")
                continue
            d, h = paired_delta(r[0], "sft", evdir)
            ax.plot([d - h, d + h], [y, y], color=C[r[1]], lw=1.4, zorder=3)
            ax.plot(d, y, marker=M[r[1]], ms=5.5, mfc=C[r[1]], mec="white", mew=0.7, ls="none", zorder=4)
        ax.axvline(0, color=INK2, lw=0.9, ls=(0, (5, 3)), zorder=1.5)
        ax.set_xlim(-4.2, 4.2)
        ax.set_xticks([-4, -2, 0, 2, 4], ["−4", "−2", "0", "+2", "+4"])
        ax.set_title(f"{lim}-token limit")
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks([n - i for i, r in enumerate(rows) if r[0] != "head"], [r[2] for r in rows if r[0] != "head"])
    axes[0].set_ylim(0.4, n + 0.6)
    fig.subplots_adjust(wspace=0.08)
    a, b = axes[0].get_position(), axes[1].get_position()
    fig.text((a.x0 + b.x1) / 2, a.y0 - 0.1, "GSM8K accuracy minus full SFT (points)", ha="center", va="top", color=INK2)
    save(fig, "weighting")


def fig_training() -> None:
    """Loss of the tokens in the loss, loss of the tokens left out, and entropy, against training steps (train_log.jsonl)."""
    series = {"sft": ("Full SFT", INK2, (0, (5, 3))), "dft": ("DFT", "#8c8c8c", (0, (1, 1.2))), "ent": ("Entropy", C["ent"], "-"),
              "rand": ("Random", C["rand"], "-"), "qd": ("QD (ours)", C["qd"], "-")}
    panels = (("kept", "Training loss\n(tokens in the loss)", (0, 1.35)), ("out", "Loss of the tokens\nleft out", (0, 1.0)),
              ("entropy", "Entropy of the predictions\n(all solution tokens)", (0, 0.5)))
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.3), sharex=True, sharey="col")
    for row, rho in zip(axes, (20, 50)):
        for ax, (key, title, ylim) in zip(row, panels):
            for k, (_, color, ls) in series.items():
                m = mean_curves(k if k in ("sft", "dft") else f"{k}{rho}")
                if not np.isnan(m[key]).all():
                    ax.plot(m["step"], m[key], color=color, lw=1.5 if ls == "-" else 1.2, ls=ls, zorder=3)
            ax.set_ylim(*ylim)
            ax.set_xlim(0, 312)
            ax.set_xticks([0, 104, 208, 312])
            if rho == 20:
                ax.set_title(title)
            else:
                ax.set_xlabel("Training step")
        row[0].set_ylabel(f"$\\rho={rho}\\%$", fontsize=9.5, color=INK)
    h = [Line2D([], [], color=c, lw=1.5 if ls == "-" else 1.2, ls=ls, label=n) for n, c, ls in series.values()]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.98), handlelength=2.0)
    fig.subplots_adjust(wspace=0.34, hspace=0.16)
    save(fig, "training")


if __name__ == "__main__":
    fig_budget()
    fig_diagnosis()
    fig_weighting()
    fig_training()
