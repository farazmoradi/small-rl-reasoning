"""Answer extraction and checking for GSM8K and MATH-500.

GSM8K: compare the final number. MATH-500: compare the last \\boxed{...}
answer, first as normalized strings, then by symbolic equivalence.
"""
from __future__ import annotations

import re

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_boxed(text: str) -> str | None:
    """Return the contents of the last \\boxed{...} (or \\fbox{...}), handling nested braces."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i].strip()
    return None


def extract_last_number(text: str) -> str | None:
    """GSM8K-style: prefer a boxed answer, then '#### x', then the last number in the text."""
    boxed = extract_boxed(text)
    if boxed is not None:
        m = _NUM.findall(boxed)
        if m:
            return _clean_number(m[-1])
    if "####" in text:
        m = _NUM.findall(text.split("####")[-1])
        if m:
            return _clean_number(m[0])
    m = _NUM.findall(text)
    return _clean_number(m[-1]) if m else None


def _clean_number(s: str) -> str:
    s = s.replace(",", "")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def gsm8k_correct(completion: str, gold: str) -> bool:
    pred = extract_last_number(completion)
    gold_num = extract_last_number(gold)
    if pred is None or gold_num is None:
        return False
    try:
        return abs(float(pred) - float(gold_num)) < 1e-6
    except ValueError:
        return pred == gold_num


_STRIP = [
    (r"\\left|\\right", ""),
    (r"\\!|\\,|\;|\\:", ""),
    (r"\\dfrac|\\tfrac", r"\\frac"),
    (r"\\text\{\s*([^}]*)\}", r"\1"),
    (r"\\mbox\{\s*([^}]*)\}", r"\1"),
    (r"\^\{?\\circ\}?", ""),
    (r"\\%|%", ""),
    (r"\$", ""),
    (r"\s+", ""),
]


def normalize_math(ans: str) -> str:
    s = ans.strip()
    for pat, rep in _STRIP:
        s = re.sub(pat, rep, s)
    s = s.rstrip(".")
    # \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    if re.fullmatch(r"\.\d+", s):
        s = "0" + s
    return s


def _sympy_equal(a: str, b: str) -> bool:
    try:
        from sympy import simplify
        from sympy.parsing.latex import parse_latex
    except Exception:
        return False
    try:
        return simplify(parse_latex(a) - parse_latex(b)) == 0
    except Exception:
        return False


def math_correct(completion: str, gold: str) -> bool:
    pred = extract_boxed(completion)
    if pred is None:
        return False
    p, g = normalize_math(pred), normalize_math(gold)
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-6
    except ValueError:
        pass
    return _sympy_equal(p, g)


def is_correct(completion: str, gold: str, task: str) -> bool:
    if task == "gsm8k":
        return gsm8k_correct(completion, gold)
    if task == "math500":
        return math_correct(completion, gold)
    raise ValueError(f"unknown task {task!r}")
