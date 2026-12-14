"""EXPLORATORY (added after the paper): use the "might be wrong" flag to escalate.

The paper found thinking length flags wrong answers (AUC 0.84-0.88). Here the flag
drives a cascade: a small model answers; if its thinking ran past a length threshold
(or hit the limit), the problem goes to a bigger model. Pairs are matched on
(dataset, problem, sample). The threshold for each target escalation rate is chosen on
4 of 5 problem folds and applied to the fifth. Escalating by thinking length is
compared with escalating the same number of problems at random and by low confidence.
Writes results/exploratory_cascade.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from anchor import data, traces  # noqa: E402
from anchor.stats import bootstrap, problem_folds  # noqa: E402

PAIRS = [("qwen3-0.6b", "qwen3-4b"), ("qwen3-1.7b", "qwen3-4b"), ("r1-distill-1.5b", "qwen3-4b")]
RATES = (0.1, 0.2, 0.3, 0.5)


def per_trace(ts):
    ar = np.arange(len(ts))
    last = ts.last
    return {(m["dataset"], m["id"], m.get("sample", 0)): (bool(ts.OK[i, last[i]]), float(ts.T[i, last[i]]),
                                                         float(ts.CONF[i, last[i]]), bool(m.get("truncated", False)))
            for i, m in zip(ar, ts.meta)}


def main():
    names = sorted({m for p in PAIRS for m in p})
    sets = {n: traces.load({n: data.fetch(n)}) for n in names}
    info = {n: per_trace(ts) for n, ts in sets.items()}
    out = {}
    for small, big in PAIRS:
        keys = sorted(set(info[small]) & set(info[big]))
        S = np.array([info[small][k] for k in keys], float)
        B = np.array([info[big][k][0] for k in keys], float)
        ok_s, conf, trunc = S[:, 0], S[:, 2], S[:, 3]
        length = S[:, 1] + 1e9 * trunc - 1e-3 * conf     # truncated first; ties broken by confidence
        tok_s = S[:, 1]
        tok_b = np.array([info[big][k][1] for k in keys])
        prob = np.array([f"{k[0]}/{k[1]}" for k in keys])
        folds = problem_folds(prob, 5)
        res = {"n": len(keys), "small_acc": ok_s.mean(), "big_acc": B.mean(), "rates": {}}
        for rate in RATES:
            esc = {"length": np.zeros(len(keys), bool), "low_conf": np.zeros(len(keys), bool)}
            stop = tok_s.copy()      # small-model tokens when it is stopped at the length threshold
            for f in range(5):
                tr, te = folds != f, folds == f
                for name, score in (("length", length), ("low_conf", -conf)):
                    thr = np.quantile(score[tr], 1 - rate)
                    esc[name][te] = score[te] >= thr
                    if name == "length" and thr < 1e9:
                        stop[te] = np.minimum(tok_s[te], thr)
            rng = np.random.default_rng(0)
            esc["random"] = rng.random(len(keys)) < esc["length"].mean()
            r = {}
            for name, e in esc.items():
                acc = np.where(e, B, ok_s)
                r[name] = {"escalated": float(e.mean()), "accuracy": float(acc.mean()),
                           "tokens": float((tok_s + e * tok_b).mean())}
            d = lambda idx: (np.where(esc["length"], B, ok_s)[idx].mean()   # noqa: E731
                             - np.where(esc["random"], B, ok_s)[idx].mean())
            r["length_minus_random_points"] = [100 * v for v in bootstrap(prob, d, B=1000)]
            share = (np.where(esc["length"], B, ok_s).mean() - ok_s.mean()) / max(B.mean() - ok_s.mean(), 1e-9)
            r["share_of_big_model_gain"] = float(share)
            r["tokens_with_early_stop"] = float((stop + esc["length"] * tok_b).mean())
            small_part, big_part = float(stop.mean()), float((esc["length"] * tok_b).mean())
            r["big_tokens_saved_vs_big_only"] = 1 - big_part / tok_b.mean()
            # cascade is cheaper than big-only when price(big token) / price(small token) exceeds:
            r["break_even_price_ratio"] = small_part / max(tok_b.mean() - big_part, 1e-9)
            res["rates"][str(rate)] = r
        res["tokens_small"], res["tokens_big"] = float(tok_s.mean()), float(tok_b.mean())
        out[f"{small}->{big}"] = res
        for rt, r in res["rates"].items():
            print(small, rt, {k: (round(v["escalated"], 3), round(v["accuracy"], 3)) for k, v in r.items() if isinstance(v, dict)},
                  [round(x, 1) for x in r["length_minus_random_points"]], round(r["share_of_big_model_gain"], 2),
                  "tok", round(r["length"]["tokens"]), round(r["tokens_with_early_stop"]), flush=True)
        print(small, "small", res["small_acc"], "big", res["big_acc"], "tok", res["tokens_small"], res["tokens_big"])
    (ROOT / "results" / "exploratory_cascade.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
