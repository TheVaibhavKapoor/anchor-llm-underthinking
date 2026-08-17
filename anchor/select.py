"""Answer selectors: choose one answer from everything a model said while reasoning.

Each selector returns, per trace, the index of a probe whose answer class is
chosen (so correctness is read from that probe). Probes with no extractable
answer (class -1) are ignored. Ties break toward the most recent class.

The probe at position j represents the thinking segment that ends at token
t_j, so it is weighted by the segment length t_j - t_{j-1}.
"""
from __future__ import annotations

import numpy as np

from .traces import TraceSet


def switches(ts: TraceSet) -> np.ndarray:
    """Number of times the probed answer class changes (ignoring empty probes)."""
    out = np.zeros(len(ts), dtype=int)
    for i in range(len(ts)):
        c = ts.CLS[i, : ts.n[i]]
        c = c[c >= 0]
        out[i] = int((c[1:] != c[:-1]).sum()) if len(c) > 1 else 0
    return out


def hesitation_rate(ts: TraceSet) -> np.ndarray:
    """Hesitation markers per 1,000 thinking tokens, at the end of thinking."""
    rows = np.arange(len(ts))
    last = ts.n - 1
    return 1000 * ts.HES[rows, last] / np.maximum(ts.T[rows, last], 1)


def _pick(ts: TraceSet, weight_fn) -> np.ndarray:
    """Probe index of the class with the highest total weight (latest probe of that class)."""
    idx = np.empty(len(ts), dtype=int)
    for i in range(len(ts)):
        n = ts.n[i]
        c = ts.CLS[i, :n]
        w = weight_fn(i, n)
        score: dict[int, float] = {}
        latest: dict[int, int] = {}
        for j in range(n):
            if c[j] < 0:
                continue
            score[c[j]] = score.get(c[j], 0.0) + w[j]
            latest[c[j]] = j
        if not score:
            idx[i] = n - 1
            continue
        best = max(score, key=lambda k: (round(score[k], 9), latest[k]))
        idx[i] = latest[best]
    return idx


def final(ts: TraceSet) -> np.ndarray:
    return ts.n - 1


def vote_count(ts: TraceSet) -> np.ndarray:
    return _pick(ts, lambda i, n: np.ones(n))


def vote_time(ts: TraceSet) -> np.ndarray:
    def w(i, n):
        t = ts.T[i, :n].astype(float)
        return np.diff(np.concatenate([[0.0], t]))
    return _pick(ts, w)


def vote_conf(ts: TraceSet) -> np.ndarray:
    return _pick(ts, lambda i, n: ts.CONF[i, :n])


def longest_run(ts: TraceSet) -> np.ndarray:
    """Class held for the longest unbroken stretch of thinking tokens."""
    idx = np.empty(len(ts), dtype=int)
    for i in range(len(ts)):
        n = ts.n[i]
        c, t = ts.CLS[i, :n], ts.T[i, :n]
        best, best_len, run_start = n - 1, -1.0, 0
        for j in range(n):
            if j == 0 or c[j] != c[j - 1]:
                run_start = j
            if c[j] < 0:
                continue
            length = t[j] - (t[run_start - 1] if run_start > 0 else 0)
            if length >= best_len:  # >= so later runs win ties
                best, best_len = j, length
        idx[i] = best
    return idx


def vote_last3(ts: TraceSet) -> np.ndarray:
    """Exploratory: majority over the last three probes only (ties go to the latest)."""
    return _pick(ts, lambda i, n: (np.arange(n) >= n - 3).astype(float))


SELECTORS = {
    "final": final,
    "vote_count": vote_count,
    "vote_time": vote_time,
    "vote_conf": vote_conf,
    "longest_run": longest_run,
}


def correct(ts: TraceSet, idx: np.ndarray) -> np.ndarray:
    return ts.OK[np.arange(len(ts)), idx]


def gated(ts: TraceSet, base_idx: np.ndarray, alt_idx: np.ndarray, sw: np.ndarray, c: int) -> np.ndarray:
    """Use the alternative selector only on traces with at least c answer switches."""
    return np.where(sw >= c, alt_idx, base_idx)
