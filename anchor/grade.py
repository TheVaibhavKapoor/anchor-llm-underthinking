"""Answer normalisation and equivalence checking for math answers."""
from __future__ import annotations

import re
from functools import lru_cache

_LATEX_NOISE = (r"\\left", r"\\right", r"\\!", r"\\,", r"\\;", r"\\ ", r"\$", r"\\displaystyle")


def normalize(ans: str | None) -> str | None:
    """Canonical string form used for a fast exact-match check."""
    if ans is None:
        return None
    s = ans.strip()
    s = re.sub(r"\\(?:text|mathrm|mbox)\{([^}]*)\}", r"\1", s)
    for pat in _LATEX_NOISE:
        s = re.sub(pat, "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\s+", "", s).rstrip(".").lower()
    s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)  # 1,000 -> 1000
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


_WARNED = False


@lru_cache(maxsize=None)
def _symbolic_equal(a: str, b: str) -> bool:
    try:
        from math_verify import parse, verify
    except ImportError:  # grading falls back to exact match; say so once
        global _WARNED
        if not _WARNED:
            import warnings
            warnings.warn("math-verify is not installed: grading falls back to exact string match, "
                          "so results will differ from the paper", RuntimeWarning, stacklevel=2)
            _WARNED = True
        return False
    try:
        pa, pb = parse("$" + a + "$"), parse("$" + b + "$")
        return bool(pa) and bool(pb) and bool(verify(pb, pa))   # math-verify expects (gold, answer)
    except Exception:  # noqa: BLE001 - malformed LaTeX from a cut-off probe
        return False


@lru_cache(maxsize=None)
def equivalent(a: str | None, b: str | None) -> bool:
    """True when answer `a` matches gold `b` (normalised string, else math-verify)."""
    if a is None or b is None:
        return False
    na, nb = normalize(a), normalize(b)
    if na == nb:
        return True
    return _symbolic_equal(a, b)
