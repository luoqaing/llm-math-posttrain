"""Robust mathematical answer extraction and SymPy-backed equivalence grading."""

from __future__ import annotations

import re
from typing import Optional

import sympy
from sympy.parsing.latex import parse_latex


def _strip_latex_wrappers(s: str) -> str:
    s = s.strip()
    # Remove enclosing dollar signs or \( \)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    s = re.sub(r"^\\\[|\\\]$", "", s).strip()
    # Remove \text{...}, \mathrm{...}, \mathbf{...}
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\{([^{}]*)\}", r"\1", s)
    # Normalize \dfrac and \tfrac to \frac
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\%", "%").replace("\\$", "").replace("$", "")
    # Remove trailing period or comma
    s = s.rstrip(".,;:")
    return s.strip()


def extract_boxed(text: str) -> Optional[str]:
    """Extract the last \\boxed{...} content handling nested braces."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def extract_answer(text: str) -> Optional[str]:
    """Extract final answer from model output supporting <answer>, ####, \\boxed{}, or last number."""
    if not text:
        return None

    # 1. Preferred: inside <answer>...</answer>
    ans_tag = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if ans_tag:
        inner = ans_tag[-1].strip()
        if "####" in inner:
            cand = inner.split("####")[-1].strip()
            if cand:
                return _strip_latex_wrappers(cand.splitlines()[0])
        boxed = extract_boxed(inner)
        if boxed is not None:
            return _strip_latex_wrappers(boxed)
        if inner:
            return _strip_latex_wrappers(inner.splitlines()[-1])

    # 2. #### marker (GSM8K style)
    if "####" in text:
        cand = text.split("####")[-1].strip()
        cand = re.sub(r"</answer>.*", "", cand, flags=re.DOTALL).strip()
        if cand:
            return _strip_latex_wrappers(cand.splitlines()[0])

    # 3. \boxed{...} (MATH style)
    boxed = extract_boxed(text)
    if boxed is not None:
        return _strip_latex_wrappers(boxed)

    # 4. Fallback: "The answer is X" or last standalone number
    m = re.findall(
        r"(?:final answer is|the answer is|answer:)\s*([^\n.]+)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return _strip_latex_wrappers(m[-1])

    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", text)
    if nums:
        return nums[-1].replace(",", "")
    return None


def has_valid_format(text: str) -> bool:
    """Check whether output adheres to <think>...</think> and <answer>#### ...</answer>."""
    pattern = r"<think>.*?</think>\s*<answer>\s*####\s*.+?</answer>"
    return bool(re.search(pattern, text, flags=re.DOTALL))


def _normalize_numeric_str(s: str) -> str:
    s = _strip_latex_wrappers(s)
    # Remove thousands commas inside numbers like 1,200
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Strip leading units/currency words if purely numeric follows
    s = s.replace(" ", "")
    return s


def _try_parse_sympy(expr: str):
    """Best-effort parse of numeric/LaTeX/algebraic expression into SymPy."""
    expr = _normalize_numeric_str(expr)
    if not expr:
        return None
    # Handle percentages e.g. 25% -> 25/100 or 25
    clean = expr[:-1] if expr.endswith("%") else expr
    # First try simple float / rational
    try:
        return sympy.nsimplify(clean, rational=True)
    except Exception:
        pass
    # Try LaTeX parser if it looks like LaTeX
    if "\\" in clean or "^" in clean or "{" in clean:
        try:
            return parse_latex(clean)
        except Exception:
            pass
    try:
        return sympy.sympify(clean)
    except Exception:
        return None


def is_equiv(pred: Optional[str], gold: Optional[str], tol: float = 1e-4) -> bool:
    """Check mathematical equivalence between predicted and ground-truth answer strings."""
    if pred is None or gold is None:
        return False

    p_norm = _normalize_numeric_str(pred)
    g_norm = _normalize_numeric_str(gold)

    if not p_norm or not g_norm:
        return False
    if p_norm.lower() == g_norm.lower():
        return True

    # Strip trailing % for comparison if one has it and the other doesn't
    if p_norm.rstrip("%").lower() == g_norm.rstrip("%").lower():
        return True

    # SymPy exact / numerical comparison
    p_sym = _try_parse_sympy(p_norm)
    g_sym = _try_parse_sympy(g_norm)
    if p_sym is not None and g_sym is not None:
        try:
            diff = sympy.simplify(p_sym - g_sym)
            if diff == 0:
                return True
        except Exception:
            pass
        try:
            p_val = complex(p_sym.evalf())
            g_val = complex(g_sym.evalf())
            if abs(p_val - g_val) <= tol * max(1.0, abs(g_val)):
                return True
        except Exception:
            pass
    return False
