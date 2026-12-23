"""Answer extraction and grading.

GSM8K: take the first number after "####"; without "####", fall back to the last number in the text and count a format error.
MATH-500: take the line after "####", else the last \\boxed{...}, else the last number;
equivalence is checked with math-verify, or by comparing normalised strings if it is not installed.
"""
from __future__ import annotations

import re

NUM_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def _clean_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "")
    return s[:-1] if s.endswith(".") else s


def _to_float(s: str | None) -> float | None:
    if s is None:
        return None
    try:
        return float(_clean_num(s))
    except ValueError:
        return None


def extract_gsm8k(text: str) -> tuple[str | None, bool]:
    """Return (predicted answer, whether the format is correct)."""
    if "####" in text:
        m = NUM_RE.search(text.split("####", 1)[1])
        return (_clean_num(m.group()) if m else None), m is not None
    nums = NUM_RE.findall(text)
    return (_clean_num(nums[-1]) if nums else None), False


def gsm8k_correct(pred: str | None, gold: str) -> bool:
    p, g = _to_float(pred), _to_float(gold)
    if p is None or g is None:
        return False
    return abs(p - g) <= 1e-6 * max(1.0, abs(g))


# --------------------------------------------------------------------------- #
# MATH-500
# --------------------------------------------------------------------------- #
def last_boxed(text: str) -> str | None:
    k = text.rfind("\\boxed{")
    if k < 0:
        return None
    i, depth = k + len("\\boxed{"), 1
    start = i
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start : i - 1] if depth == 0 else None


def extract_math(text: str) -> tuple[str | None, bool]:
    if "####" in text:
        rest = text.split("####", 1)[1].strip()
        line = rest.splitlines()[0].strip() if rest else ""
        return (line or None), bool(line)
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed.strip(), True
    nums = NUM_RE.findall(text)
    return (_clean_num(nums[-1]) if nums else None), False


_STRIP = [r"\left", r"\right", r"\!", r"\,", r"\;", r"\:", "$", r"^\circ", r"^{\circ}", r"\%", "%", " "]


def _normalize_latex(s: str) -> str:
    s = s.strip().rstrip(".")
    for t in _STRIP:
        s = s.replace(t, "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{([^}]*)\}", r"\1", s)
    return s


def math_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    try:
        from math_verify import parse, verify

        g = parse(f"${gold}$")
        for cand in (f"${pred}$", pred):
            if g and verify(g, parse(cand)):
                return True
    except Exception:  # noqa: BLE001 -- math-verify failed to parse or is missing: compare strings instead
        pass
    a, b = _normalize_latex(pred), _normalize_latex(gold)
    if a == b:
        return True
    fa, fb = _to_float(a), _to_float(b)
    return fa is not None and fb is not None and abs(fa - fb) <= 1e-6 * max(1.0, abs(fb))
