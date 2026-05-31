"""Download the public reasoning traces used in the experiments.

The traces come from Liu Xuanzhi, "Settled but Still Thinking" (2026),
https://github.com/bob0612/small-lrm-overthinking . Each line is one sampled
reasoning trace with a forced answer probe every ~128 thinking tokens. That
repository has no license file, so we do not copy the data into this repo:
it is downloaded at a pinned commit and cached locally.
"""
from __future__ import annotations

import os
import urllib.request

SOURCE_REPO = "bob0612/small-lrm-overthinking"
SOURCE_COMMIT = "021b621b6a2f3f9a2141fecad40592fddf2f48ae"
MODELS = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "r1-distill-1.5b")
MODEL_LABELS = {
    "qwen3-0.6b": "Qwen3-0.6B",
    "qwen3-1.7b": "Qwen3-1.7B",
    "qwen3-4b": "Qwen3-4B",
    "r1-distill-1.5b": "R1-Distill-1.5B",
}
DEFAULT_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")


def trace_url(model: str) -> str:
    return (f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}"
            f"/results/{model}/traces_probes.jsonl")


def fetch(model: str, cache_dir: str = DEFAULT_CACHE) -> str:
    """Return the local path of a model's trace file, downloading it once."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {MODELS}")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{model}.jsonl")
    if not os.path.exists(path):
        tmp = path + ".part"
        urllib.request.urlretrieve(trace_url(model), tmp)
        os.replace(tmp, path)
    return path
