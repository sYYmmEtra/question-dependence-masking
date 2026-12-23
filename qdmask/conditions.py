"""The experimental conditions. They differ only in which tokens enter the loss and with what weight.

The first 7 are the planned conditions of the first round. Five more were added before the second round was trained:
entropy top 20% (the selection rule used in the literature), and QD top / random at 10% and 80% (for the budget curve).
The rest were added after the first test results and are exploratory:
- repairs of QD (39% of the QD top 20% are tokens the model already predicts): select only among tokens it has not
  learned, select within the entropy top 40%, position-level QD (KL), soft weighting; also entropy 10% / 50%;
- controls for soft weighting (double the entropy top 20% / a random 20% instead), and soft weighting at 30% / 50%;
- hard mask plus weighting inside the mask: train on the entropy top 50% and double 40% of it (20% of the body),
  chosen by QD, at random, or by entropy.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Condition:
    name: str
    loss: str              # "ce": cross-entropy; "dft": each token's loss times sg(p)
    select: str | None     # None: all response tokens; "top" / "bottom": by score; "random": at random
    rho: float | None      # share to select (body only; the answer tail always counts)
    label: str             # name shown in tables
    score: str = "qd"      # score used by top / bottom: "qd"; "ent": entropy of the base model at this position, given the question;
                           # "kl": position-level QD, how much the question changes the whole prediction (scripts/score_kl.py)
    within: str | None = None  # select only among: "unknown": base-model probability (with question) < UNKNOWN_P; "ent40": entropy top 40%
    weight: float | None = None  # soft weighting: train on all tokens, multiply the selected ones by weight (None = train on selected only)
    boost: str | None = None     # weight a part of the hard mask: highest "qd" / "ent", or "random"
    boost_rho: float | None = None  # number weighted = round(boost_rho x body tokens in the hard mask)
    boost_weight: float = 2.0

    @property
    def needs_scores(self) -> bool:
        return self.select in ("top", "bottom")


CONDITIONS: dict[str, Condition] = {
    c.name: c
    for c in [
        Condition("sft", "ce", None, None, "Full SFT"),
        Condition("dft", "dft", None, None, "DFT"),
        Condition("qd20", "ce", "top", 0.2, "QD top 20%"),
        Condition("qd50", "ce", "top", 0.5, "QD top 50%"),
        Condition("rand20", "ce", "random", 0.2, "Random 20%"),
        Condition("rand50", "ce", "random", 0.5, "Random 50%"),
        Condition("qdlow20", "ce", "bottom", 0.2, "QD lowest 20% (reverse)"),
        Condition("ent20", "ce", "top", 0.2, "Entropy top 20%", score="ent"),
        Condition("qd10", "ce", "top", 0.1, "QD top 10%"),
        Condition("rand10", "ce", "random", 0.1, "Random 10%"),
        Condition("qd80", "ce", "top", 0.8, "QD top 80%"),
        Condition("rand80", "ce", "random", 0.8, "Random 80%"),
        Condition("qdhard20", "ce", "top", 0.2, "QD top 20% among tokens not yet learned", within="unknown"),
        Condition("entqd20", "ce", "top", 0.2, "QD top 20% within entropy top 40%", within="ent40"),
        Condition("qdkl20", "ce", "top", 0.2, "Position-level QD (KL) top 20%", score="kl"),
        Condition("qdw20", "ce", "top", 0.2, "All tokens, QD top 20% weighted ×2", weight=2.0),
        Condition("ent10", "ce", "top", 0.1, "Entropy top 10%", score="ent"),
        Condition("ent50", "ce", "top", 0.5, "Entropy top 50%", score="ent"),
        Condition("entw20", "ce", "top", 0.2, "All tokens, entropy top 20% weighted ×2", score="ent", weight=2.0),
        Condition("randw20", "ce", "random", 0.2, "All tokens, random 20% weighted ×2", weight=2.0),
        Condition("qdw30", "ce", "top", 0.3, "All tokens, QD top 30% weighted ×2", weight=2.0),
        Condition("qdw50", "ce", "top", 0.5, "All tokens, QD top 50% weighted ×2", weight=2.0),
        Condition("ent50qdw", "ce", "top", 0.5, "Entropy top 50%, of which QD top 40% weighted ×2", score="ent",
                  boost="qd", boost_rho=0.4),
        Condition("ent50randw", "ce", "top", 0.5, "Entropy top 50%, of which random 40% weighted ×2", score="ent",
                  boost="random", boost_rho=0.4),
        Condition("ent50entw", "ce", "top", 0.5, "Entropy top 50%, of which entropy top 40% weighted ×2", score="ent",
                  boost="ent", boost_rho=0.4),
    ]
}


UNKNOWN_P = 0.9  # "already learned": the base model, given the question, assigns the token a probability >= 0.9


def get(name: str) -> Condition:
    if name not in CONDITIONS:
        raise SystemExit(f"Unknown condition {name}; choose from: {', '.join(CONDITIONS)}")
    return CONDITIONS[name]
