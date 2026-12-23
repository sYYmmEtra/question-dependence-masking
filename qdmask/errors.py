"""Classify wrong GSM8K answers by recomputing every equation in the output.

- arithmetic: at least one equation whose two sides differ
- setup:      equations were found and all are correct, but the answer is still wrong
- truncated:  generation hit the length limit
- no_answer:  no answer could be extracted
- unchecked:  no equation that can be checked

How equations are found: split each line at "=" and take the expression touching the equals sign on both sides (the end of the
left part, the start of the right part), made only of digits, operators, brackets, $, % and spaces. A chain such as
"2 * 23 - 4 = 46 - 4 = 42" is checked as two equations; fractions (= 1/4) and percentages (= 85%) on the right also work.
At least one side must contain an operator.

On GSM8K's own training solutions (which should all be correct) about 1% are flagged by mistake, mostly because units or words
sit inside an expression ("60 students x 2/3 = 40") or because of typos in the dataset.
"""
from __future__ import annotations

import ast
import operator
import re

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_EXPR_CHARS = set("0123456789.+-*/()$% ")
_HAS_OP_RE = re.compile(r"\d\s*%?\s*\)?\s*[\+\-\*/]\s*\(?\s*\$?\d")
_SENTENCE_DOT = re.compile(r"\.(?!\d)")  # full stop (a dot not followed by a digit)


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def safe_eval(expr: str, percent: bool = True) -> float:
    """percent=True: read N% as N/100; False: ignore the % sign."""
    expr = expr.replace("$", "")
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)" if percent else r"\1", expr)
    return _eval(ast.parse(expr.strip(), mode="eval"))


def _prepare(text: str) -> str:
    t = text.replace("×", "*").replace("÷", "/").replace("−", "-")
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)          # thousands separators
    t = re.sub(r"(?<=[\d\)])\s*[xX]\s*(?=[\d\(\$])", " * ", t)  # 3 x 4
    return t


_OP_WORDS = {"x", "times", "by", "plus", "minus"}


def _trailing_expr(seg: str) -> str:
    """The expression at the end of the left part. Returns "" (not checked) if letters cut it off ("x + 5 =", "60 students x 2/3 =")."""
    i = len(seg)
    while i > 0 and seg[i - 1] in _EXPR_CHARS:
        i -= 1
    raw = _SENTENCE_DOT.split(seg[i:])[-1]
    if i > 0 and raw is not None and seg[i - 1].isalpha() and raw == seg[i:]:
        word = re.findall(r"[A-Za-z]+$", seg[:i])
        if raw.strip()[:1] in "+-*/" or (word and word[-1].lower() in _OP_WORDS):
            return ""
    s = raw.strip().lstrip("+*/").strip()
    while s.count("(") > s.count(")") and s.startswith("("):
        s = s[1:].strip()
    return s


def _leading_expr(seg: str) -> str:
    """The expression at the start of the right part. Returns "" (not checked) if a letter variable follows ("= 200 - 16 - x")."""
    i = 0
    while i < len(seg) and seg[i] in _EXPR_CHARS:
        i += 1
    raw = _SENTENCE_DOT.split(seg[:i])[0]
    if raw == seg[:i] and i < len(seg) and seg[i].isalpha():
        word = re.match(r"[^\W\d_]+", seg[i:]).group(0)  # accepts Unicode letters, like isalpha()
        if raw.strip()[-1:] in "+-*/" or word.lower() in _OP_WORDS:
            return ""
    s = raw.strip().rstrip("+-*/").strip()
    while s.count(")") > s.count("(") and s.endswith(")"):
        s = s[:-1].strip()
    return s


def find_equations(text: str) -> list[tuple[str, str]]:
    """All equations that can be checked, as (left, right) expression strings."""
    eqs = []
    for line in _prepare(text).split("\n"):
        segs = line.split("=")
        for a, b in zip(segs, segs[1:]):
            lhs, rhs = _trailing_expr(a), _leading_expr(b)
            if not re.search(r"\d", lhs) or not re.search(r"\d", rhs):
                continue
            if not (_HAS_OP_RE.search(lhs) or _HAS_OP_RE.search(rhs)):
                continue
            eqs.append((lhs, rhs))
    return eqs


def _decimals(expr: str) -> int | None:
    """Number of decimals if expr is a plain number (with optional $ or %), else None."""
    m = re.fullmatch(r"\$?\s*-?\d+(?:\.(\d+))?\s*%?", expr.strip())
    if not m:
        return None
    return len(m.group(1)) if m.group(1) else 0


def equation_ok(lhs: str, rhs: str) -> bool | None:
    """True if correct, False if wrong, None if it cannot be computed.

    The tolerance follows the decimals of the plain-number side (rounded results count as correct, e.g. 10/3 = 3.33).
    % is ambiguous ("100 - 15 = 85%" means 85), so an equation is correct if either reading holds.
    """
    try:
        lv = {safe_eval(lhs, True), safe_eval(lhs, False)}
        rv = {safe_eval(rhs, True), safe_eval(rhs, False)}
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
        return None
    ds = [d for d in (_decimals(lhs), _decimals(rhs)) if d is not None]
    tol = 0.5 * 10 ** (-min(ds)) + 1e-9 if ds else 1e-6
    return any(abs(a - b) <= max(tol, 1e-6 * abs(b)) for a in lv for b in rv)


def classify(text: str, *, correct: bool, pred: str | None, finish_reason: str | None) -> str:
    if correct:
        return "correct"
    if finish_reason == "length":
        return "truncated"
    if pred is None:
        return "no_answer"
    checked = [equation_ok(lhs, rhs) for lhs, rhs in find_equations(text)]
    checked = [c for c in checked if c is not None]
    if any(c is False for c in checked):
        return "arithmetic"
    if checked:
        return "setup"
    return "unchecked"
