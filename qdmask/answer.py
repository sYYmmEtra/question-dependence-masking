"""Answer extraction and grading.

GSM8K: take the first number after "####"; without "####", fall back to the last number in the text and count a format error.
MATH-500: take the line after "####", else the last \\boxed{...}, else the last number;
equivalence is checked with math-verify, or by comparing normalised strings if it is not installed.
Plain-text notation such as (5,∞) or 3√13 counts as the LaTeX it stands for.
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
    return p is not None and p == g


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


_PLAIN_NUM = re.compile(r"-?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)")  # commas only as thousands separators, so that "0,2" is not 2
_FN = r"(?:sin|cos|tan|cot|sec|csc|log|ln)"
_SYMBOLS = {"−": "-", "–": "-", "×": r"\times ", "·": r"\cdot ", "∞": r"\infty ", "∪": r"\cup ", "π": r"\pi ", "θ": r"\theta ",
            "°": r"^\circ "}


def plain_to_latex(s: str) -> str:
    """Rewrite plain-text notation as LaTeX: (5,∞), 3√13, sqrt(3), -pi/6, 137 1/2, cotx.

    Models trained on plain-text solutions write answers this way, and math-verify does not read all of it.
    """
    s = s.strip().strip("$").strip().rstrip(".")
    for k, v in _SYMBOLS.items():
        s = s.replace(k, v)
    s = re.sub(r"√\s*\(([^()]*)\)", r"\\sqrt{\1}", s)
    s = re.sub(r"√\s*(\d+|[a-zA-Z])", r"\\sqrt{\1}", s)
    s = re.sub(r"(?<![\\a-zA-Z])sqrt\s*\(([^()]*)\)", r"\\sqrt{\1}", s)
    s = re.sub(r"(?<![\\a-zA-Z])(?:infinity|infty|inf)(?![a-zA-Z])", r"\\infty ", s)
    s = re.sub(r"(?<![\\a-zA-Z])pi(?![a-zA-Z])", r"\\pi ", s)
    s = re.sub(r"(?<=\s)U(?=\s)", r"\\cup ", s)
    s = re.sub(rf"(?<![\\a-zA-Z])({_FN})\s*(?=[a-zA-Z(\d\\])", r"\\\1 ", s)
    s = re.sub(r"(?<![\d/.])(\d+)\s+(?:and\s+)?(\d+)/(\d+)(?![\d/])", r"\1\\frac{\2}{\3}", s)  # mixed number
    return s.replace("*", r" \cdot ")


def _vector_to_tuple(gold: str) -> str:
    """\\begin{pmatrix} a \\\\ b \\end{pmatrix} -> (a, b); anything else is returned unchanged."""
    m = re.fullmatch(r"\s*\\begin\{pmatrix\}([^&]*)\\end\{pmatrix\}\s*", gold)
    return "(" + ", ".join(x.strip() for x in m.group(1).split(r"\\")) + ")" if m else gold


def math_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    latex = plain_to_latex(pred)
    golds = {gold, _vector_to_tuple(gold)} if latex.startswith("(") else {gold}
    try:
        from math_verify import parse, verify

        # Always parse the answer as one LaTeX formula. Without the $ signs, math-verify looks for a number anywhere in the
        # text and would accept 50\pi for 50.
        for g in golds:
            parsed = parse(f"${g}$")
            if parsed and any(verify(parsed, parse(f"${p}$")) for p in {pred, latex}):
                return True
    except Exception:  # noqa: BLE001 -- math-verify failed to parse or is missing: compare strings instead
        pass
    a = {_normalize_latex(pred), _normalize_latex(latex)}
    b = {_normalize_latex(x) for x in (gold, plain_to_latex(gold))}
    if a & b:
        return True
    na, nb = _normalize_latex(pred), _normalize_latex(gold)
    return bool(_PLAIN_NUM.fullmatch(na) and _PLAIN_NUM.fullmatch(nb)) and _to_float(na) == _to_float(nb)
