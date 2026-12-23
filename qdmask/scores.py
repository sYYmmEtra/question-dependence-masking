"""Read and write the score file data/scores/train_scores.npz (plus a .meta.json of the same name).

For every training problem: response token ids, log p with the question, log p without it, entropy of the prediction with it.
QD score s_t = logp_q - logp_0. Training checks the token ids first, in case the tokenisation changed but the scores did not.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .paths import scores_dir

FIELDS = ("logp_q", "logp_0", "ent_q")


def default_path() -> Path:
    return scores_dir() / "train_scores.npz"


def kl_path(path: Path) -> Path:
    """Position-level QD (scripts/score_kl.py) is stored next to the score file, which is left unchanged."""
    return path.with_name("train_kl.npz")


def meta_path(path: Path) -> Path:
    return path.with_suffix(".meta.json")


def save(path: Path, rows: list[dict], meta: dict) -> None:
    rows = sorted(rows, key=lambda r: r["idx"])
    lens = np.array([len(r["resp_ids"]) for r in rows], dtype=np.int64)
    arrays = {
        "idx": np.array([r["idx"] for r in rows], dtype=np.int64),
        "offsets": np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
        "resp_ids": np.concatenate([np.asarray(r["resp_ids"], dtype=np.int64) for r in rows]),
    }
    for f in FIELDS:
        arrays[f] = np.concatenate([np.asarray(r[f], dtype=np.float32) for r in rows])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    meta_path(path).write_text(json.dumps(meta, ensure_ascii=False, indent=2))


class ScoreFile:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else default_path()
        if not self.path.exists():
            raise SystemExit(f"Score file {self.path} not found: run scripts/score_tokens.py first")
        z = np.load(self.path)
        self.idx = z["idx"]
        self.offsets = z["offsets"]
        self.resp_ids = z["resp_ids"]
        self.arr = {f: z[f] for f in FIELDS}
        self.pos = {int(i): k for k, i in enumerate(self.idx)}
        mp = meta_path(self.path)
        self.meta = json.loads(mp.read_text()) if mp.exists() else {}
        kp = kl_path(self.path)
        if kp.exists():
            k = np.load(kp)
            if not (np.array_equal(k["idx"], self.idx) and np.array_equal(k["offsets"], self.offsets)
                    and np.array_equal(k["resp_ids"], self.resp_ids)):
                raise SystemExit(f"{kp} does not match the score file, which was recomputed: run scripts/score_kl.py --force again")
            self.arr["kl"] = k["kl"]

    def __contains__(self, idx: int) -> bool:
        return int(idx) in self.pos

    def get(self, idx: int) -> dict:
        k = self.pos[int(idx)]
        a, b = self.offsets[k], self.offsets[k + 1]
        out = {"resp_ids": self.resp_ids[a:b]}
        for f in self.arr:
            out[f] = self.arr[f][a:b]
        out["s"] = out["logp_q"] - out["logp_0"]
        return out
