"""Statistics: paired exact McNemar test, unbiased pass@k estimate, majority vote."""
from __future__ import annotations

from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from math import comb


def half_up(x: float, digits: int = 1) -> str:
    """Round halves up, as in the report. f"{x:.1f}" follows the binary value instead: 3.25 -> 3.2 but 14.25 -> 14.2 or 14.3."""
    return str(Decimal(repr(round(float(x), 9))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def mcnemar_exact(a_right: list[bool], b_right: list[bool]) -> dict:
    """Compare models A and B on the same problems. b = A right and B wrong, c = A wrong and B right; two-sided exact binomial test."""
    if len(a_right) != len(b_right):
        raise ValueError("the two result lists have different lengths")
    b = sum(1 for x, y in zip(a_right, b_right) if x and not y)
    c = sum(1 for x, y in zip(a_right, b_right) if y and not x)
    n = b + c
    if n == 0:
        p = 1.0
    else:
        tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2**n
        p = min(1.0, 2 * tail)
    return {"a_only": b, "b_only": c, "p_value": p}


def pass_at_k(n: int, c: int, k: int) -> float:
    """Estimated probability that at least one of k samples is right, given c right out of n (Chen et al. 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def majority(preds: list[str | None]) -> str | None:
    votes = Counter(p for p in preds if p is not None)
    return votes.most_common(1)[0][0] if votes else None
