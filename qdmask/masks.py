"""Which response tokens enter the loss. Depends on numpy only, so it can be tested without a GPU.

Terms:
- Tail: the tokens from the last "####" to <|im_end|>. Every condition trains on them, so every model learns the answer
  format and when to stop. Selection happens only in the body, the part before the tail.
- Copied token: a token of a content word that also occurs in the question. Content word = a number, or an English word of
  at least 3 letters that is not a stop word.
- k = round(rho * body tokens), at least 1. The fallback rule (exclude copied tokens) keeps k and picks from the other tokens.
"""
from __future__ import annotations

import re

import numpy as np

from .data import ANSWER_MARK

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each every few for from further
    had has have having he her here hers herself him himself his how if in into is it its itself just
    many me more most much my myself no nor not now of off on once only or other our ours ourselves out
    over own per same she should so some such than that the their theirs them themselves then there
    these they this those through to too under until up very was we were what when where which while
    who whom why will with would you your yours yourself yourselves
    """.split()
)

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)*")


def _norm(word: str) -> str:
    return word.replace(",", "") if word[0].isdigit() else word.lower()


def content_words(text: str) -> list[tuple[int, int, str]]:
    """(start, end, normalised word). Numbers lose thousands separators, words are lower-cased."""
    out = []
    for m in WORD_RE.finditer(text):
        n = _norm(m.group(0))
        if n[0].isdigit() or (len(n) >= 3 and n not in STOPWORDS):
            out.append((m.start(), m.end(), n))
    return out


def copy_flags(question: str, response: str, offsets) -> np.ndarray:
    """For each response token: does it belong to a content word that occurs in the question?"""
    qwords = {n for _, _, n in content_words(question)}
    spans = [(s, e) for s, e, n in content_words(response) if n in qwords]
    flags = np.zeros(len(offsets), dtype=bool)
    for i, (a, b) in enumerate(offsets):
        if b <= a:
            continue
        for s, e in spans:
            if a < e and s < b:
                flags[i] = True
                break
    return flags


def tail_flags(response: str, offsets) -> np.ndarray:
    """Tail: tokens overlapping the last "####" or anything after it, plus the final <|im_end|>."""
    flags = np.zeros(len(offsets), dtype=bool)
    flags[-1] = True
    k = response.rfind(ANSWER_MARK)
    if k >= 0:
        for i, (_, b) in enumerate(offsets):
            if b > k:
                flags[i] = True
    return flags


def n_keep(n_body: int, rho: float) -> int:
    if n_body <= 0:
        return 0
    return max(1, int(np.floor(rho * n_body + 0.5)))


def select(
    scores: np.ndarray | None,
    body: np.ndarray,
    eligible: np.ndarray,
    rho: float,
    mode: str,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pick k = round(rho * |body|) tokens from eligible.

    mode: "top" highest scores, "bottom" lowest scores, "random". Ties go to the earlier position (stable sort).
    """
    k = min(n_keep(int(body.sum()), rho), int(eligible.sum()))
    idx = np.flatnonzero(eligible)
    if mode == "top":
        order = idx[np.argsort(-scores[idx], kind="stable")]
    elif mode == "bottom":
        order = idx[np.argsort(scores[idx], kind="stable")]
    elif mode == "random":
        if rng is None:
            raise ValueError("random mode needs rng")
        order = rng.permutation(idx)
    else:
        raise ValueError(f"Unknown selection mode {mode}")
    out = np.zeros(len(body), dtype=bool)
    out[order[:k]] = True
    return out


def loss_mask(
    mode: str | None,
    rho: float | None,
    *,
    tail: np.ndarray,
    scores: np.ndarray | None = None,
    copy: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    allow: np.ndarray | None = None,
) -> np.ndarray:
    """Loss mask of one response (True = in the loss).

    mode=None: all tokens (full SFT, DFT).
    copy given: fallback rule, copied tokens cannot be picked by score (top / bottom); random selection is unaffected.
    allow given: pick only where allow is True; k still follows the body length, and all are taken if fewer than k are allowed.
    """
    if mode is None:
        return np.ones(len(tail), dtype=bool)
    body = ~tail
    eligible = body
    if copy is not None and mode in ("top", "bottom"):
        eligible = body & ~copy
    if allow is not None:
        eligible = eligible & allow
    return select(scores, body, eligible, rho, mode, rng) | tail
