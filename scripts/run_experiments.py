"""Run the pre-registered experiments (paper/PREREGISTRATION.md) and write results/results.json.

Usage:  python scripts/run_experiments.py      (CPU, a few minutes)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from anchor import data, select, traces  # noqa: E402
from anchor.stats import auc, bootstrap, problem_folds  # noqa: E402

BUCKETS = ("GSM8K", "MATH L1-2", "MATH L3-4", "MATH L5", "AIME")
EASY = ("GSM8K", "MATH L1-2")
HARD = ("MATH L5", "AIME")
C_GRID = list(range(1, 16))


def _logit_fit_predict(Xtr, ytr, Xte, iters=500, lr=0.5):
    """Plain standardised logistic regression by gradient descent (no extra dependency)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    A, B = np.column_stack([A, np.ones(len(A))]), np.column_stack([B, np.ones(len(B))])
    w = np.zeros(A.shape[1])
    y = ytr.astype(float)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        w -= lr * A.T @ (p - y) / len(y)
    return B @ w


def bucket(m):
    if m["dataset"] == "gsm8k":
        return "GSM8K"
    if m["dataset"] == "aime":
        return "AIME"
    return "MATH L1-2" if m["level"] <= 2 else ("MATH L3-4" if m["level"] <= 4 else "MATH L5")


def r3(x):
    return None if x is None else round(float(x), 4)


def main():
    t0 = time.time()
    ts_all = traces.load({m: data.fetch(m) for m in data.MODELS})
    print(f"loaded {len(ts_all)} traces in {time.time() - t0:.0f}s", flush=True)
    out = {"n_traces": len(ts_all), "models": {}}
    models = ts_all.field("model")
    for m in data.MODELS:
        ts = ts_all.subset(models == m)
        keys = ts.problem_keys()
        b = np.array([bucket(x) for x in ts.meta])
        hard, easy = np.isin(b, HARD), np.isin(b, EASY)
        sw = select.switches(ts)
        hes = select.hesitation_rate(ts)
        idx = {name: fn(ts) for name, fn in select.SELECTORS.items()}
        ok = {name: select.correct(ts, ix).astype(float) for name, ix in idx.items()}
        final_ok = ok["final"].astype(bool)
        any_ok = (ts.OK & (np.arange(ts.OK.shape[1])[None, :] < ts.n[:, None])).any(1)
        res = {"label": data.MODEL_LABELS[m]}

        # ---- H1: switching and hesitation vs correctness on hard problems
        hk = keys[hard]
        sw_h, hes_h, wrong_h = sw[hard].astype(float), hes[hard], ~final_ok[hard]

        def diff(v):
            return lambda ix: (v[ix][wrong_h[ix]].mean() - v[ix][~wrong_h[ix]].mean()
                               if wrong_h[ix].any() and (~wrong_h[ix]).any() else None)
        res["H1"] = {
            "n_hard": int(hard.sum()), "n_wrong": int(wrong_h.sum()),
            "switches_correct": r3(sw_h[~wrong_h].mean()), "switches_wrong": r3(sw_h[wrong_h].mean()),
            "switches_diff": [r3(x) for x in bootstrap(hk, diff(sw_h))],
            "hes_rate_correct": r3(hes_h[~wrong_h].mean()), "hes_rate_wrong": r3(hes_h[wrong_h].mean()),
            "hes_rate_diff": [r3(x) for x in bootstrap(hk, diff(hes_h))],
            "auc_switches_wrong": [r3(x) for x in bootstrap(hk, lambda ix: auc(sw_h[ix], wrong_h[ix]))],
            "auc_hes_wrong": [r3(x) for x in bootstrap(hk, lambda ix: auc(hes_h[ix], wrong_h[ix]))],
            # all problems, for context
            "switches_correct_all": r3(sw[final_ok].mean()), "switches_wrong_all": r3(sw[~final_ok].mean()),
        }

        # ---- H2: selectors vs final on hard problems (and descriptively everywhere)
        res["H2"] = {}
        for name in select.SELECTORS:
            if name == "final":
                continue
            a, f = ok[name][hard], ok["final"][hard]
            res["H2"][name] = {
                "acc_final": r3(f.mean()), "acc": r3(a.mean()),
                "diff_pts": [r3(100 * x) for x in bootstrap(hk, lambda ix: a[ix].mean() - f[ix].mean())],
            }
        res["by_bucket"] = {bk: {name: r3(ok[name][b == bk].mean()) for name in ok} | {"any_probe_correct": r3(any_ok[b == bk].mean())}
                            for bk in BUCKETS}
        res["overall"] = {name: r3(ok[name].mean()) for name in ok} | {"any_probe_correct": r3(any_ok.mean())}
        # how often the final answer was wrong although a correct answer had been held earlier ("abandoned")
        # ... and how often the final answer was right although a wrong answer had been held earlier ("recovered")
        valid = (np.arange(ts.OK.shape[1])[None, :] < ts.n[:, None]) & (ts.CLS >= 0)
        any_wrong = (valid & ~ts.OK.astype(bool)).any(1)
        res["recovered_pct"] = {bk: r3(100 * (any_wrong & final_ok)[b == bk].mean()) for bk in BUCKETS}
        res["abandoned_correct_pct"] = {bk: r3(100 * (any_ok & ~final_ok)[b == bk].mean()) for bk in BUCKETS}
        res["recovered_pct_all"] = r3(100 * (any_wrong & final_ok).mean())
        res["abandoned_correct_pct_all"] = r3(100 * (any_ok & ~final_ok).mean())

        # ---- H3: gated trajectory vote, threshold chosen by grouped 5-fold CV
        folds = problem_folds(keys, k=5, seed=0)
        gated_ok = np.zeros(len(ts))
        chosen = []
        for f in range(5):
            tr, te = folds != f, folds == f
            accs = [select.correct(ts, select.gated(ts, idx["final"], idx["vote_time"], sw, c))[tr].mean() for c in C_GRID]
            c_best = C_GRID[int(np.argmax(accs))]
            chosen.append(c_best)
            g = select.correct(ts, select.gated(ts, idx["final"], idx["vote_time"], sw, c_best)).astype(float)
            gated_ok[te] = g[te]
        fo = ok["final"]
        res["H3"] = {
            "chosen_c": chosen,
            "acc_final": r3(fo.mean()), "acc_gated": r3(gated_ok.mean()),
            "diff_all_pts": [r3(100 * x) for x in bootstrap(keys, lambda ix: gated_ok[ix].mean() - fo[ix].mean())],
            "diff_easy_pts": [r3(100 * x) for x in bootstrap(keys[easy], lambda ix: gated_ok[easy][ix].mean() - fo[easy][ix].mean())],
            "diff_hard_pts": [r3(100 * x) for x in bootstrap(hk, lambda ix: gated_ok[hard][ix].mean() - fo[hard][ix].mean())],
            "by_bucket": {bk: {"final": r3(fo[b == bk].mean()), "gated": r3(gated_ok[b == bk].mean())} for bk in BUCKETS},
        }
        # ---- Exploratory (not pre-registered): switching as a label-free "lost" flag.
        # Abstain on the traces with the most switches; report accuracy on the answered rest.
        cov = {}
        rng = np.random.default_rng(0)
        jitter = rng.random(len(ts)) * 1e-3  # break ties at random
        order = np.argsort(sw + jitter)  # fewest switches first
        for c_ in (1.0, 0.9, 0.8, 0.7):
            keep = order[: int(round(c_ * len(ts)))]
            cov[str(c_)] = {"acc": r3(fo[keep].mean()), "share_of_errors_flagged": r3(1 - (1 - fo[keep]).sum() / max(1, (1 - fo).sum()))}
        res["selective"] = cov
        # baselines: longer traces and lower final-probe confidence are also "lost" signals
        rows = np.arange(len(ts))
        scores = {"switches": sw.astype(float),
                  "length": ts.T[rows, ts.last].astype(float),
                  "low_conf": -ts.CONF[rows, ts.last].astype(float)}
        res["flag_auc"] = {k: [r3(x) for x in bootstrap(keys, lambda ix, v=v: auc(v[ix], ~final_ok[ix]))] for k, v in scores.items()}
        res["flag_err_at_10pct"] = {}
        for k, v in scores.items():
            top = np.argsort(-(v + jitter))[: int(round(0.1 * len(ts)))]
            res["flag_err_at_10pct"][k] = r3((1 - fo[top]).sum() / max(1, (1 - fo).sum()))
        both = (np.argsort(np.argsort(scores["switches"] + jitter)) + np.argsort(np.argsort(scores["length"] + jitter))).astype(float)
        res["flag_auc"]["switches+length(rank sum)"] = [r3(x) for x in bootstrap(keys, lambda ix: auc(both[ix], ~final_ok[ix]))]
        res["auc_switches_wrong_all"] = res["flag_auc"]["switches"]
        # does switching add information beyond length? grouped 5-fold CV logistic regression
        X_len = np.log1p(scores["length"])[:, None]
        X_both = np.column_stack([X_len[:, 0], np.log1p(scores["switches"])])
        cv, preds = {}, {}
        for name_, X in (("length", X_len), ("length+switches", X_both)):
            pred = np.zeros(len(ts))
            for f in range(5):
                tr, te = folds != f, folds == f
                pred[te] = _logit_fit_predict(X[tr], ~final_ok[tr], X[te])
            preds[name_] = pred
            cv[name_] = [r3(x) for x in bootstrap(keys, lambda ix, p=pred: auc(p[ix], ~final_ok[ix]))]
        cv["delta_auc"] = [r3(x) for x in bootstrap(keys, lambda ix: auc(preds["length+switches"][ix], ~final_ok[ix])
                                                     - auc(preds["length"][ix], ~final_ok[ix]))]
        res["flag_cv_logit"] = cv
        # paired AUC difference: switches minus low final confidence (positive = switches better)
        res["flag_auc_diff_switches_minus_lowconf"] = [r3(x) for x in bootstrap(
            keys, lambda ix: auc(scores["switches"][ix], ~final_ok[ix]) - auc(scores["low_conf"][ix], ~final_ok[ix]))]

        # ---- EXPLORATORY (added in a validation pass): truncation, rates, conditional flips, last-3 vote
        trunc = np.array([bool(x["truncated"]) for x in ts.meta])
        nt = ~trunc
        rate = sw / np.maximum(ts.n - 1, 1)
        hn = hard & nt
        ex = {"truncated_pct_all": r3(100 * trunc.mean()), "truncated_pct_hard": r3(100 * trunc[hard].mean()),
              "errors_truncated_pct": r3(100 * (trunc & ~final_ok).sum() / max(1, (~final_ok).sum())),
              "acc_truncated": r3(final_ok[trunc].mean()) if trunc.any() else None,
              "acc_not_truncated": r3(final_ok[nt].mean())}
        hk_n = keys[hn]
        ex["H1_not_truncated"] = {
            "n": int(hn.sum()), "n_wrong": int((~final_ok[hn]).sum()),
            "switches_correct": r3(sw[hn & final_ok].mean()), "switches_wrong": r3(sw[hn & ~final_ok].mean()) if (hn & ~final_ok).any() else None,
            "auc_switches_wrong": [r3(x) for x in bootstrap(hk_n, lambda ix: auc(sw[hn][ix].astype(float), ~final_ok[hn][ix]))],
            "auc_switch_rate_wrong": [r3(x) for x in bootstrap(hk_n, lambda ix: auc(rate[hn][ix], ~final_ok[hn][ix]))]}
        ex["auc_switch_rate_wrong_hard"] = [r3(x) for x in bootstrap(hk, lambda ix: auc(rate[hard][ix], ~final_ok[hard][ix]))]
        kn = keys[nt]
        ex["flag_auc_not_truncated"] = {k: [r3(x) for x in bootstrap(kn, lambda ix, v=v[nt]: auc(v[ix], ~final_ok[nt][ix]))]
                                        for k, v in scores.items()}
        # conditional flip probabilities, and recovery ignoring the first three probes
        pos = np.arange(ts.OK.shape[1])[None, :]
        ever_ok = any_ok
        ever_wrong_late = (valid & (pos >= 3) & ~ts.OK.astype(bool)).any(1)
        ex["p_end_wrong_given_ever_right"] = r3(100 * (~final_ok[ever_ok]).mean()) if ever_ok.any() else None
        ex["p_end_right_given_ever_wrong"] = r3(100 * final_ok[any_wrong].mean()) if any_wrong.any() else None
        ex["recovered_pct_all_after_probe3"] = r3(100 * (ever_wrong_late & final_ok).mean())
        # last-3 vote baseline vs final, on hard problems and overall
        l3 = select.correct(ts, select.vote_last3(ts)).astype(float)
        ex["vote_last3"] = {"acc_hard": r3(l3[hard].mean()), "acc_all": r3(l3.mean()),
                            "diff_pts_hard": [r3(100 * x) for x in bootstrap(hk, lambda ix: l3[hard][ix].mean() - ok["final"][hard][ix].mean())],
                            "diff_pts_all": [r3(100 * x) for x in bootstrap(keys, lambda ix: l3[ix].mean() - ok["final"][ix].mean())]}
        res["exploratory_validation"] = ex
        # distribution of switches, for the figure
        res["switch_hist"] = {"correct": np.bincount(np.minimum(sw[hard & final_ok], 20), minlength=21).tolist(),
                              "wrong": np.bincount(np.minimum(sw[hard & ~final_ok], 20), minlength=21).tolist()}
        out["models"][m] = res
        print(f"{m}: done ({time.time() - t0:.0f}s)", flush=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote results/results.json")


if __name__ == "__main__":
    main()
