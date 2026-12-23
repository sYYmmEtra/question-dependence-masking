import numpy as np
import pytest

from qdmask import data as qdata
from qdmask import masks
from qdmask.conditions import CONDITIONS

RAW = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72"
QUESTION = ("Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
            "How many clips did Natalia sell altogether in April and May?")


def test_clean_and_gold():
    sol = qdata.clean_solution(RAW)
    assert "<<" not in sol and sol.endswith("#### 72")
    assert "48/2 = 24 clips" in sol
    assert qdata.gold_from_solution("blah\n#### 1,234") == "1234"


def test_smallmath_records():
    raw = [
        {"problem_idx": 15, "answer": "83", "problem": "Find $x$.", "level": 4, "source_competition": "HMMT February 2026",
         "original_problem": "...", "solution_url": None},
        {"problem_idx": 2, "answer": "-1", "problem": "Find $y$.", "level": 1, "source_competition": "UKMT SMC 2026"},
    ]
    assert qdata.smallmath_records(raw) == [
        {"idx": 0, "question": "Find $x$.", "answer": "83", "level": 4, "competition": "HMMT February 2026",
         "problem_idx": 15},
        {"idx": 1, "question": "Find $y$.", "answer": "-1", "level": 1, "competition": "UKMT SMC 2026", "problem_idx": 2},
    ]


def test_splits_deterministic_disjoint():
    tr, dev = qdata.make_splits(7473, 500, 2026)
    tr2, dev2 = qdata.make_splits(7473, 500, 2026)
    assert dev == dev2 and tr == tr2
    assert len(dev) == 500 and len(tr) == 6973
    assert not set(tr) & set(dev)
    assert qdata.make_splits(7473, 500, 1)[1] != dev


def _offsets(text, pieces):
    """Build offsets from the given pieces, plus (L, L) for <|im_end|>."""
    out, i = [], 0
    for p in pieces:
        j = text.index(p, i)
        out.append((j, j + len(p)))
        i = j + len(p)
    return out + [(len(text), len(text))]


SOL = qdata.clean_solution(RAW)
# Same pieces as the Qwen3.5 tokenizer: one token per digit, spaces are separate tokens
PIECES = ["N", "atal", "ia", " sold", " ", "4", "8", "/", "2", " =", " ", "2", "4", " clips", " in", " May", ".", "\n",
          "N", "atal", "ia", " sold", " ", "4", "8", "+", "2", "4", " =", " ", "7", "2", " clips", " altogether", " in",
          " April", " and", " May", ".", "\n", "####", " ", "7", "2"]


def test_tail_flags():
    off = _offsets(SOL, PIECES)
    tail = masks.tail_flags(SOL, off)
    assert tail.sum() == 5  # "####", " ", "7", "2", <|im_end|>
    assert tail[-5:].all() and not tail[:-5].any()


def test_copy_flags():
    off = _offsets(SOL, PIECES)
    copy = masks.copy_flags(QUESTION, SOL, off)
    toks = PIECES + ["<END>"]
    copied = {toks[i] for i in np.flatnonzero(copy)}
    # Natalia, 48, clips, May, altogether, April occur in the question; 24 and 72 do not; "in" and "and" are stop words
    assert {"N", "atal", "ia", " clips", " May", " altogether", " April"} <= copied
    assert " in" not in copied and " and" not in copied and " sold" in copied
    i24 = [i for i in range(11, 13)]
    assert not copy[i24].any(), "24 is not in the question"
    assert copy[5] and copy[6], "both digit tokens of 48 are copied"
    i72 = PIECES.index("7")
    assert not copy[i72]
    assert not copy[-1]


def test_select_counts_and_modes():
    body = np.array([True] * 10 + [False] * 2)
    scores = np.arange(12, dtype=float)
    top = masks.select(scores, body, body, 0.2, "top")
    assert top.sum() == 2 and top[8] and top[9]
    bot = masks.select(scores, body, body, 0.2, "bottom")
    assert bot.sum() == 2 and bot[0] and bot[1]
    rnd = masks.select(None, body, body, 0.5, "random", np.random.default_rng(0))
    assert rnd.sum() == 5 and not rnd[10:].any()
    assert masks.n_keep(3, 0.2) == 1 and masks.n_keep(0, 0.2) == 0 and masks.n_keep(13, 0.5) == 7


def test_select_ties_stable():
    body = np.ones(5, dtype=bool)
    sel = masks.select(np.zeros(5), body, body, 0.4, "top")
    assert list(np.flatnonzero(sel)) == [0, 1]


def test_loss_mask_nocopy_keeps_k_and_excludes_copies():
    tail = np.array([False] * 8 + [True, True])
    scores = np.array([9, 8, 7, 1, 1, 1, 1, 1, 0, 0], dtype=float)
    copy = np.array([True, True, False, False, False, False, False, False, False, False])
    m = masks.loss_mask("top", 0.25, tail=tail, scores=scores, copy=copy)
    assert list(np.flatnonzero(m)) == [2, 3, 8, 9]  # k = 2: skips the two copied tokens
    m0 = masks.loss_mask("top", 0.25, tail=tail, scores=scores)
    assert list(np.flatnonzero(m0)) == [0, 1, 8, 9]
    # The fallback rule does not affect random selection
    r = masks.loss_mask("random", 0.25, tail=tail, copy=copy, rng=np.random.default_rng(1))
    assert r.sum() == 4 and r[8] and r[9]
    assert masks.loss_mask(None, None, tail=tail).all()


def test_random_mask_reproducible():
    tail = np.zeros(20, dtype=bool)
    tail[-1] = True
    a = masks.loss_mask("random", 0.2, tail=tail, rng=np.random.default_rng([0, 17]))
    b = masks.loss_mask("random", 0.2, tail=tail, rng=np.random.default_rng([0, 17]))
    c = masks.loss_mask("random", 0.2, tail=tail, rng=np.random.default_rng([1, 17]))
    assert (a == b).all() and a.sum() == 5
    assert not (a == c).all()


def test_conditions():
    assert set(CONDITIONS) == {"sft", "dft", "qd20", "qd50", "rand20", "rand50", "qdlow20",
                               "ent20", "qd10", "rand10", "qd80", "rand80",
                               "qdhard20", "entqd20", "qdkl20", "qdw20", "ent10", "ent50",
                               "entw20", "randw20", "qdw30", "qdw50", "ent50qdw", "ent50randw", "ent50entw"}
    assert CONDITIONS["qdhard20"].within == "unknown" and CONDITIONS["entqd20"].within == "ent40"
    assert CONDITIONS["qdkl20"].score == "kl" and CONDITIONS["qdw20"].weight == 2.0
    assert CONDITIONS["entw20"].score == "ent" and CONDITIONS["entw20"].weight == 2.0
    assert CONDITIONS["randw20"].select == "random" and CONDITIONS["randw20"].weight == 2.0
    assert [CONDITIONS[f"qdw{r}"].rho for r in (20, 30, 50)] == [0.2, 0.3, 0.5]
    for c, b in (("ent50qdw", "qd"), ("ent50randw", "random"), ("ent50entw", "ent")):
        x = CONDITIONS[c]
        assert (x.score, x.select, x.rho, x.boost, x.boost_rho, x.boost_weight, x.weight) == ("ent", "top", 0.5, b, 0.4, 2.0, None)
    assert CONDITIONS["ent20"].score == "ent" and CONDITIONS["ent20"].select == "top" and CONDITIONS["ent20"].needs_scores
    assert all(CONDITIONS[c].score == "qd" for c in ("qd10", "qd20", "qd50", "qd80", "qdlow20"))
    assert [CONDITIONS[f"qd{r}"].rho for r in (10, 20, 50, 80)] == [0.1, 0.2, 0.5, 0.8]
    assert [CONDITIONS[f"rand{r}"].rho for r in (10, 20, 50, 80)] == [0.1, 0.2, 0.5, 0.8]
    assert CONDITIONS["qdlow20"].select == "bottom" and CONDITIONS["qdlow20"].needs_scores
    assert not CONDITIONS["rand20"].needs_scores
    assert CONDITIONS["dft"].loss == "dft" and CONDITIONS["dft"].select is None


@pytest.mark.parametrize("text,words", [("I have 1,000 apples.", ["1000", "apples"]), ("The cat", ["cat"])])
def test_content_words(text, words):
    assert [w for _, _, w in masks.content_words(text)] == words
