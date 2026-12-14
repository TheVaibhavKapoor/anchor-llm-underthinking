"""Length-triggered cascade: a small reasoning model answers unless it thinks too long.

The paper's practical finding: thinking length is the best cheap "might be wrong" flag
(AUC 0.84-0.88, better than answer churn or the model's confidence). Here the flag
decides where compute goes. The small model runs with a token cap equal to a length
threshold. If it finishes under the cap its answer is used. If it hits the cap, it is
stopped there and the request goes to the big model.

In the public traces (scripts/exploratory_cascade.py), escalating the 20% longest
problems to Qwen3-4B recovered 51-81% of the 4B's accuracy gain over the small model and
cut the 4B's tokens by 56-60%. The threshold is fitted without labels: it is simply the
length quantile that gives your target escalation rate on your own prompts.

    anchor-cascade collect prompts.txt --small qwen3-1.7b --small-url http://localhost:8000/v1
    anchor-cascade fit lengths.jsonl --rate 0.2          # -> cascade.json
    anchor-cascade run "question" --small ... --big ... --big-url ...

Works with any OpenAI-compatible chat API (vLLM, SGLang, llama.cpp, Ollama, hosted).
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request

import numpy as np


class Endpoint:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 600):
        self.model = model
        self.url = (base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "none")
        self.timeout = timeout

    def chat(self, prompt: str, max_tokens: int, **extra) -> dict:
        body = {"model": self.model, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}], **extra}
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        ch = out["choices"][0]
        return {"text": (ch.get("message") or {}).get("content") or "",
                "finish": ch.get("finish_reason"),
                "tokens": int((out.get("usage") or {}).get("completion_tokens", 0))}


def fit_threshold(records: list[dict], rate: float) -> dict:
    """Length cap that sends about ``rate`` of requests to the big model (no labels needed).

    records: {"tokens": completion tokens, "finished": bool} from the small model run with a
    generous cap. Runs that did not finish count as longer than any finished run.
    """
    if not 0 < rate < 1:
        raise ValueError("rate must be between 0 and 1")
    t = np.array([r["tokens"] if r["finished"] else np.inf for r in records], float)
    unfinished = float(np.mean(~np.isfinite(t)))
    if unfinished >= rate:
        cap = int(np.min([r["tokens"] for r in records if not r["finished"]]))
        note = (f"{unfinished:.0%} of runs never finished; escalating exactly those "
                "(the rate is at least that high)")
    else:
        cap = int(np.quantile(t[np.isfinite(t)], 1 - (rate - unfinished) / (1 - unfinished)))
        note = None
    return {"threshold": cap, "rate": rate, "expected_rate": float(np.mean(t >= cap)),
            "n": len(records), "note": note}


class Cascade:
    def __init__(self, small: Endpoint, big: Endpoint, threshold: int, big_max_tokens: int = 32768):
        self.small, self.big, self.threshold, self.big_max = small, big, threshold, big_max_tokens

    def __call__(self, prompt: str) -> dict:
        s = self.small.chat(prompt, self.threshold)
        if s["finish"] != "length" and s["text"].strip():
            return {"answer": s["text"], "model": self.small.model, "escalated": False,
                    "small_tokens": s["tokens"], "big_tokens": 0}
        b = self.big.chat(prompt, self.big_max)
        return {"answer": b["text"], "model": self.big.model, "escalated": True,
                "small_tokens": s["tokens"], "big_tokens": b["tokens"]}


def collect(prompts: list[str], small: Endpoint, max_tokens: int, out_path: str) -> int:
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["prompt"] for l in open(out_path) if l.strip()}
    n = 0
    with open(out_path, "a") as f:
        for p in prompts:
            if p in done:
                continue
            r = small.chat(p, max_tokens)
            f.write(json.dumps({"prompt": p, "tokens": r["tokens"], "finished": r["finish"] != "length"}) + "\n")
            f.flush()
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anchor-cascade", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="run the small model on your prompts and record lengths")
    c.add_argument("prompts"); c.add_argument("--small", required=True); c.add_argument("--small-url")
    c.add_argument("--max-tokens", type=int, default=16384); c.add_argument("-o", "--out", default="lengths.jsonl")
    f = sub.add_parser("fit", help="pick the length threshold for a target escalation rate")
    f.add_argument("lengths"); f.add_argument("--rate", type=float, default=0.2)
    f.add_argument("-o", "--out", default="cascade.json")
    r = sub.add_parser("run", help="answer one prompt through the cascade")
    r.add_argument("prompt"); r.add_argument("--config", default="cascade.json")
    r.add_argument("--threshold", type=int)
    r.add_argument("--small", required=True); r.add_argument("--small-url")
    r.add_argument("--big", required=True); r.add_argument("--big-url")
    r.add_argument("--big-max-tokens", type=int, default=32768)
    a = ap.parse_args(argv)

    if a.cmd == "collect":
        prompts = [l.strip() for l in open(a.prompts) if l.strip()]
        n = collect(prompts, Endpoint(a.small, a.small_url), a.max_tokens, a.out)
        print(f"recorded {n} runs in {a.out}")
    elif a.cmd == "fit":
        res = fit_threshold([json.loads(l) for l in open(a.lengths) if l.strip()], a.rate)
        json.dump(res, open(a.out, "w"), indent=2)
        print(f"threshold {res['threshold']} tokens -> about {res['expected_rate']:.0%} escalated "
              f"(from {res['n']} runs)" + (f"\nnote: {res['note']}" if res["note"] else ""))
    else:
        thr = a.threshold or json.load(open(a.config))["threshold"]
        out = Cascade(Endpoint(a.small, a.small_url), Endpoint(a.big, a.big_url), thr, a.big_max_tokens)(a.prompt)
        print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
