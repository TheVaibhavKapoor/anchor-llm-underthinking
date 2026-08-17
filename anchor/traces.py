"""Load probed reasoning traces into padded numpy arrays.

Conventions (following the data authors' accounting):
* Each probe forces the model to box an answer at thinking position ``t``.
  Reading a probe costs ``PROBE_SUFFIX_TOKENS`` prompt tokens plus the answer
  tokens (approximated as characters + 1), or ``PROBE_MAX_NEW`` if no answer
  could be extracted.
* The last probe stands for "thinking ran to its natural end". When the model
  wrote its own boxed answer after thinking (and was not cut off by the token
  limit), that natural answer replaces the forced last probe.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import pickle
from dataclasses import dataclass

import numpy as np

from .grade import equivalent

PROBE_SUFFIX_TOKENS = 11
PROBE_MAX_NEW = 40


def probe_cost(ans: str | None) -> int:
    return PROBE_SUFFIX_TOKENS + (len(ans) + 1 if ans is not None else PROBE_MAX_NEW)


def _classes(answers: list[str | None]) -> list[int]:
    """Map each answer to an equivalence-class id within one trace (-1 = no answer)."""
    reps: list[str] = []
    out = []
    for a in answers:
        if a is None:
            out.append(-1)
            continue
        for i, r in enumerate(reps):
            if equivalent(a, r):
                out.append(i)
                break
        else:
            reps.append(a)
            out.append(len(reps) - 1)
    return out


@dataclass
class TraceSet:
    """All traces of one or more models, as padded arrays of shape (N, P)."""

    meta: list[dict]          # per trace: model, id, dataset, level, sample, truncated
    T: np.ndarray             # thinking tokens at each probe
    OK: np.ndarray            # probe answer is correct
    CLS: np.ndarray           # answer class id (-1 none)
    CONF: np.ndarray          # probability of the probed answer
    COST: np.ndarray          # tokens needed to read the probe
    HES: np.ndarray           # cumulative hesitation markers ("wait", "hmm", ...)
    n: np.ndarray             # number of real probes per trace

    def __len__(self) -> int:
        return len(self.meta)

    @property
    def last(self) -> np.ndarray:
        return self.n - 1

    def subset(self, mask: np.ndarray) -> "TraceSet":
        idx = np.flatnonzero(mask)
        return TraceSet([self.meta[i] for i in idx], self.T[idx], self.OK[idx], self.CLS[idx],
                        self.CONF[idx], self.COST[idx], self.HES[idx], self.n[idx])

    def field(self, key: str) -> np.ndarray:
        return np.array([m[key] for m in self.meta])

    def problem_keys(self) -> np.ndarray:
        """Identifier of the underlying problem (shared by samples and models)."""
        return np.array([m["id"] for m in self.meta])


def parse_trace(r: dict) -> dict:
    """Grade one raw trace record and return per-probe lists."""
    probes = [dict(p) for p in r["probes"]]
    natural = r.get("natural_answer")
    if natural is not None and not r.get("truncated", False):
        if probes[-1]["ans"] is None or not equivalent(probes[-1]["ans"], natural):
            # the forced probe's log-prob belongs to a different answer; the model committed to
            # its natural answer on its own, so treat that answer as fully confident
            probes[-1]["logp"] = 0.0
        probes[-1]["ans"] = natural
    answers = [p["ans"] for p in probes]
    gold = r["gold"]
    return {
        "t": [p["t"] for p in probes],
        "ok": [equivalent(a, gold) for a in answers],
        "cls": _classes(answers),
        "conf": [math.exp(p["logp"]) if p["ans"] is not None and p.get("logp") is not None else 0.0
                 for p in probes],
        "cost": [probe_cost(a) for a in answers],
        "hes": [p.get("n_hes", 0) for p in probes],
    }


def build(records: list[tuple[str, dict]], parsed: list[dict] | None = None) -> TraceSet:
    """records: list of (model name, raw trace dict)."""
    if parsed is None:
        parsed = [parse_trace(r) for _, r in records]
    P = max(len(p["t"]) for p in parsed)
    N = len(parsed)

    def pad(key, fill, dtype):
        a = np.full((N, P), fill, dtype=dtype)
        for i, p in enumerate(parsed):
            v = p[key]
            a[i, : len(v)] = v
            a[i, len(v):] = v[-1] if key in ("t", "hes") else fill
        return a

    meta = [{"model": m, "id": r["id"], "dataset": r["dataset"], "level": r["level"],
             "sample": r["sample"], "truncated": bool(r.get("truncated", False))} for m, r in records]
    return TraceSet(meta, pad("t", 0, np.int64), pad("ok", False, bool), pad("cls", -1, np.int64),
                    pad("conf", 0.0, float), pad("cost", 0, np.int64), pad("hes", 0, np.int64),
                    np.array([len(p["t"]) for p in parsed]))


PARSE_VERSION = 2  # 2: natural-answer confidence fix and math-verify (gold, answer) order


def _parse_file(path: str, workers: int) -> list[dict]:
    """Grade every trace of one file, caching the result next to it (grading is the slow part)."""
    cache = f"{path}.graded-v{PARSE_VERSION}.pkl"  # bump PARSE_VERSION whenever grading changes
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        with open(cache, "rb") as f:
            return pickle.load(f)
    with open(path) as f:
        raw = [json.loads(line) for line in f if line.strip()]
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            parsed = pool.map(parse_trace, raw, chunksize=16)
    else:
        parsed = [parse_trace(r) for r in raw]
    with open(cache, "wb") as f:
        pickle.dump(parsed, f)
    return parsed


def load(paths: dict[str, str], workers: int | None = None) -> TraceSet:
    """paths: model name -> jsonl file."""
    workers = workers or os.cpu_count() or 1
    records, parsed = [], []
    for model, path in paths.items():
        with open(path) as f:
            records += [(model, json.loads(line)) for line in f if line.strip()]
        parsed += _parse_file(path, workers)
    return build(records, parsed)
