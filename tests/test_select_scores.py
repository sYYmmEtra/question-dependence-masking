"""train.build_examples: QD conditions select by QD, entropy conditions by entropy; the copy-check definition does not affect entropy."""
import sys
from types import SimpleNamespace

import numpy as np

from qdmask.conditions import CONDITIONS
from qdmask.paths import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import train  # noqa: E402

TEXT = "a b c d e f g h i j\n#### 7"


class FakeEnc:
    def encode(self, question, response):
        # One token per character, plus one <|im_end|>
        offsets = [(i, i + 1) for i in range(len(TEXT))] + [(len(TEXT), len(TEXT))]
        return SimpleNamespace(prompt_q=[1, 2], resp=list(range(len(offsets))), text=TEXT, offsets=offsets)


class FakeScores:
    def __init__(self, n, with_kl=True):
        rng = np.random.default_rng(0)
        self.s, self.ent, self.kl = rng.normal(size=n), rng.normal(size=n), rng.random(n)
        self.logp_q = np.log(rng.uniform(0.3, 1.0, size=n))  # about 1/7 of the tokens have p >= 0.9 ("already learned")
        self.with_kl = with_kl

    def get(self, idx):
        out = {"resp_ids": np.arange(len(self.s)), "s": self.s, "ent_q": self.ent, "logp_q": self.logp_q}
        if self.with_kl:
            out["kl"] = self.kl
        return out


def test_entropy_group_selects_by_entropy():
    enc = FakeEnc()
    n = len(enc.encode("", "").resp)
    sf = FakeScores(n)
    rec = [{"idx": 0, "question": "q", "solution": TEXT}]
    body = np.zeros(n, dtype=bool)
    body[: TEXT.index("####")] = True
    k = int(np.floor(0.2 * body.sum() + 0.5))

    def picked(cond, definition):
        w = train.build_examples(enc, rec, CONDITIONS[cond], sf, definition, 0, True)[0]["w"].astype(bool)
        return set(np.flatnonzero(w & body))

    top = lambda x: set(np.flatnonzero(body)[np.argsort(-x[body], kind="stable")[:k]])  # noqa: E731
    assert picked("ent20", None) == top(sf.ent)
    assert picked("qd20", "qd") == top(sf.s)
    assert picked("ent20", None) != picked("qd20", "qd")
    assert train.mask_definition(CONDITIONS["ent20"]) is None
    assert train.mask_definition(CONDITIONS["rand20"]) is None


def _setup():
    enc = FakeEnc()
    n = len(enc.encode("", "").resp)
    body = np.zeros(n, dtype=bool)
    body[: TEXT.index("####")] = True
    return enc, n, body, [{"idx": 0, "question": "q", "solution": TEXT}]


def _w(enc, rec, cond, sf, definition="qd"):
    return train.build_examples(enc, rec, CONDITIONS[cond], sf, definition, 0, True)[0]["w"]


def test_new_groups_selection_rules():
    import pytest

    enc, n, body, rec = _setup()
    sf = FakeScores(n)
    k = int(np.floor(0.2 * body.sum() + 0.5))
    tail = ~body

    def top(x, among):
        idx = np.flatnonzero(among)
        return set(idx[np.argsort(-x[idx], kind="stable")[:k]])

    # Select only among tokens not yet learned
    unknown = body & (np.exp(sf.logp_q) < 0.9)
    assert set(np.flatnonzero(_w(enc, rec, "qdhard20", sf).astype(bool) & body)) == top(sf.s, unknown)
    # Select by QD within the entropy top 40%
    k40 = int(np.floor(0.4 * body.sum() + 0.5))
    ent40 = np.zeros(n, dtype=bool)
    ent40[np.flatnonzero(body)[np.argsort(-sf.ent[body], kind="stable")[:k40]]] = True
    got = set(np.flatnonzero(_w(enc, rec, "entqd20", sf).astype(bool) & body))
    assert got == top(sf.s, ent40) and got <= set(np.flatnonzero(ent40))
    # Position-level QD (KL)
    assert set(np.flatnonzero(_w(enc, rec, "qdkl20", sf).astype(bool) & body)) == top(sf.kl, body)
    assert train.mask_definition(CONDITIONS["qdkl20"]) is None
    # Soft weighting: all tokens, QD top 20% with weight 2, tail with weight 1
    w = _w(enc, rec, "qdw20", sf)
    assert (w > 0).all() and set(np.flatnonzero(w == 2.0)) == top(sf.s, body) and (w[tail] == 1.0).all()
    # Controls for soft weighting: double the entropy top 20% / a random 20% (the same tokens as the random 20% condition)
    w = _w(enc, rec, "entw20", sf)
    assert (w > 0).all() and set(np.flatnonzero(w == 2.0)) == top(sf.ent, body) and (w[tail] == 1.0).all()
    w = _w(enc, rec, "randw20", sf)
    rand = set(np.flatnonzero(_w(enc, rec, "rand20", sf).astype(bool) & body))
    assert (w > 0).all() and set(np.flatnonzero(w == 2.0)) == rand and len(rand) == k and (w[tail] == 1.0).all()
    assert train.mask_definition(CONDITIONS["entw20"]) is None and train.mask_definition(CONDITIONS["randw20"]) is None
    # Soft weighting at 50%: the half with the highest QD has weight 2
    k50 = int(np.floor(0.5 * body.sum() + 0.5))
    w = _w(enc, rec, "qdw50", sf)
    top50 = set(np.flatnonzero(body)[np.argsort(-sf.s[body], kind="stable")[:k50]])
    assert (w > 0).all() and set(np.flatnonzero(w == 2.0)) == top50 and (w[tail] == 1.0).all()
    # Hard mask + weighting inside: entropy top 50% (same as ent50), 40% of it with weight 2; other tokens 0, tail 1
    ent50 = _w(enc, rec, "ent50", sf)
    kept = ent50.astype(bool) & body
    kb = int(np.floor(0.4 * kept.sum() + 0.5))

    def top_in(x):
        idx = np.flatnonzero(kept)
        return set(idx[np.argsort(-x[idx], kind="stable")[:kb]])

    for c, want in (("ent50qdw", top_in(sf.s)), ("ent50entw", top_in(sf.ent)), ("ent50randw", None)):
        w = _w(enc, rec, c, sf)
        assert ((w > 0) == ent50.astype(bool)).all() and (w[tail] == 1.0).all(), c
        two = set(np.flatnonzero(w == 2.0))
        assert len(two) == kb and two <= set(np.flatnonzero(kept)) and set(np.unique(w)) == {0.0, 1.0, 2.0}, c
        if want is not None:
            assert two == want, c
    assert top_in(sf.s) != top_in(sf.ent)
    # The entropy mask ignores the copy-check definition; the QD-weighted part uses it
    assert (_w(enc, rec, "ent50qdw", sf, "qd_nocopy") > 0).sum() == (ent50 > 0).sum()
    with pytest.raises(SystemExit, match="copy-check"):  # needs the copy-check decision, which does not exist here
        train.mask_definition(CONDITIONS["ent50qdw"])
    assert train.mask_definition(CONDITIONS["ent50randw"]) is None and train.mask_definition(CONDITIONS["ent50entw"]) is None
    # Entropy 10% / 50%
    for r in (10, 50):
        kk = int(np.floor(r / 100 * body.sum() + 0.5))
        sel = set(np.flatnonzero(_w(enc, rec, f"ent{r}", sf).astype(bool) & body))
        assert sel == set(np.flatnonzero(body)[np.argsort(-sf.ent[body], kind="stable")[:kk]])
    # The KL condition fails if score_kl.py has not been run
    with pytest.raises(SystemExit, match="score_kl"):
        _w(enc, rec, "qdkl20", FakeScores(n, with_kl=False))


def test_kl_sidecar(tmp_path):
    import pytest

    from qdmask import scores

    rows = [{"idx": i, "resp_ids": [1, 2, 3][: i + 1], "logp_q": [-0.1] * (i + 1), "logp_0": [-0.5] * (i + 1),
             "ent_q": [0.3] * (i + 1)} for i in range(3)]
    path = tmp_path / "train_scores.npz"
    scores.save(path, rows, {})
    assert "kl" not in scores.ScoreFile(path).get(1)
    sf = scores.ScoreFile(path)
    np.savez(scores.kl_path(path), idx=sf.idx, offsets=sf.offsets, resp_ids=sf.resp_ids,
             kl=np.arange(6, dtype=np.float32))
    assert list(scores.ScoreFile(path).get(2)["kl"]) == [3.0, 4.0, 5.0]
    np.savez(scores.kl_path(path), idx=sf.idx, offsets=sf.offsets, resp_ids=sf.resp_ids + 1,
             kl=np.arange(6, dtype=np.float32))
    with pytest.raises(SystemExit, match="does not match"):
        scores.ScoreFile(path)
