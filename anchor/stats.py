"""Problem-level resampling statistics."""
from __future__ import annotations

import numpy as np


def problem_folds(keys: np.ndarray, k: int = 5, seed: int = 0) -> np.ndarray:
    uniq = np.unique(keys)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {u: perm[i] % k for i, u in enumerate(uniq)}
    return np.array([fold_of[x] for x in keys])


def bootstrap(keys: np.ndarray, stat, B: int = 2000, seed: int = 0):
    """Point estimate and 95% CI of stat(index array), resampling problems with replacement."""
    uniq, inv = np.unique(keys, return_inverse=True)
    members = [np.flatnonzero(inv == u) for u in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[p] for p in pick])
        v = stat(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    point = stat(np.arange(len(keys)))
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan))
    return float(point), float(lo), float(hi)


def auc(score: np.ndarray, positive: np.ndarray):
    """Probability that a random positive scores higher than a random negative (ties count half)."""
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):  # average ranks for ties
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i: j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    rp = r[: len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
