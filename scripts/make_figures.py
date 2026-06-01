"""Make the paper's figures and markdown tables from results/results.json."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
BUCKETS = ("GSM8K", "MATH L1-2", "MATH L3-4", "MATH L5", "AIME")
SEL = [("vote_count", "Vote (count)"), ("vote_time", "Vote (time)"),
       ("vote_conf", "Vote (confidence)"), ("longest_run", "Longest run")]
NAVY, TEAL, CORAL, GREY = "#1F3A5F", "#2A9D8F", "#E76F51", "#9AA3B5"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def fmt(ci, pct=False):
    p, lo, hi = ci
    f = "{:+.1f}" if pct else "{:.2f}"
    return f"{f.format(p)} [{f.format(lo)}, {f.format(hi)}]"


def main():
    R = json.load(open(os.path.join(RES, "results.json")))
    os.makedirs(FIG, exist_ok=True)
    models = list(R["models"])
    labels = [R["models"][m]["label"] for m in models]

    # Fig 1: answer switches on hard problems, correct vs wrong
    fig, axes = plt.subplots(1, len(models), figsize=(13, 3.0), sharey=True)
    for ax, m, lab in zip(axes, models, labels):
        h = R["models"][m]["switch_hist"]
        for key, c, name in (("correct", TEAL, "final answer correct"), ("wrong", CORAL, "final answer wrong")):
            v = np.array(h[key], float)
            ax.step(range(len(v)), v / v.sum(), where="mid", color=c, lw=2, label=name)
        ax.set_title(lab)
        ax.set_xlabel("answer switches (20 = 20+)")
    axes[0].set_ylabel("share of hard traces")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.savefig(os.path.join(FIG, "fig1_switches.png"))
    plt.close(fig)

    # Fig 2: selector accuracy minus final-answer accuracy on hard problems
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    w = 0.8 / len(SEL)
    cols = [GREY, NAVY, TEAL, CORAL]
    for j, (k, name) in enumerate(SEL):
        for i, m in enumerate(models):
            p, lo, hi = R["models"][m]["H2"][k]["diff_pts"]
            x = i + j * w - 0.4 + w / 2
            ax.bar(x, p, w, color=cols[j], label=name if i == 0 else None)
            ax.plot([x, x], [lo, hi], color="black", lw=1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(len(models)), labels)
    ax.set_ylabel("accuracy vs final answer\n(points, hard problems)")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(os.path.join(FIG, "fig2_voting.png"))
    plt.close(fig)

    # Fig 3: how well each label-free signal flags a wrong final answer
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    sigs = [("low_conf", "Low final confidence", GREY), ("switches", "Answer switches", CORAL), ("length", "Trace length", NAVY)]
    w = 0.8 / (len(sigs) + 1)
    for j, (k, name, c) in enumerate(sigs):
        for i, m in enumerate(models):
            p, lo, hi = R["models"][m]["flag_auc"][k]
            x = i + j * w - 0.4 + w / 2
            ax.bar(x, p, w, color=c, label=name if i == 0 else None)
            ax.plot([x, x], [lo, hi], color="black", lw=1)
    for i, m in enumerate(models):
        p, lo, hi = R["models"][m]["flag_cv_logit"]["length+switches"]
        x = i + len(sigs) * w - 0.4 + w / 2
        ax.bar(x, p, w, color=TEAL, label="Length + switches (CV)" if i == 0 else None)
        ax.plot([x, x], [lo, hi], color="black", lw=1)
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(range(len(models)), labels)
    ax.set_ylabel("AUC for flagging\na wrong final answer")
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(os.path.join(FIG, "fig3_flags.png"))
    plt.close(fig)

    # Tables
    L = []
    L.append("## Table 1. H1: answer switches and hesitation on hard problems (MATH L5 + AIME)\n")
    L.append("| Model | wrong / hard | switches (correct → wrong) | diff [95% CI] | AUC switches | hesitation/1k tok diff [95% CI] | AUC hesitation |")
    L.append("|---|---|---|---|---|---|---|")
    for m, lab in zip(models, labels):
        h = R["models"][m]["H1"]
        L.append(f"| {lab} | {h['n_wrong']} / {h['n_hard']} | {h['switches_correct']:.1f} → {h['switches_wrong']:.1f} | "
                 f"{fmt(h['switches_diff'])} | {fmt(h['auc_switches_wrong'])} | {fmt(h['hes_rate_diff'])} | {fmt(h['auc_hes_wrong'])} |")
    L.append("\n## Table 2. H2: accuracy on hard problems, selector minus final answer (points)\n")
    L.append("| Model | final acc | " + " | ".join(n for _, n in SEL) + " |")
    L.append("|---|---|" + "---|" * len(SEL))
    for m, lab in zip(models, labels):
        H = R["models"][m]["H2"]
        L.append(f"| {lab} | {100 * H['vote_time']['acc_final']:.1f}% | " + " | ".join(fmt(H[k]["diff_pts"], True) for k, _ in SEL) + " |")
    L.append("\n## Table 3. H3: gated vote (CV-chosen switch threshold) minus final answer (points)\n")
    L.append("| Model | chosen c per fold | all problems | easy (GSM8K, MATH L1-2) | hard |")
    L.append("|---|---|---|---|---|")
    for m, lab in zip(models, labels):
        H = R["models"][m]["H3"]
        L.append(f"| {lab} | {H['chosen_c']} | {fmt(H['diff_all_pts'], True)} | {fmt(H['diff_easy_pts'], True)} | {fmt(H['diff_hard_pts'], True)} |")
    L.append("\n## Table 4. Headroom: accuracy of the final answer vs. any probe correct, by difficulty\n")
    L.append("| Model | " + " | ".join(BUCKETS) + " |")
    L.append("|---|" + "---|" * len(BUCKETS))
    for m, lab in zip(models, labels):
        B = R["models"][m]["by_bucket"]
        L.append(f"| {lab} | " + " | ".join(f"{100 * B[b]['final']:.1f} / {100 * B[b]['any_probe_correct']:.1f}" for b in BUCKETS) + " |")
    L.append("\n## Table 5. Exploratory: flagging wrong final answers (all problems)\n")
    L.append("| Model | AUC length | AUC switches | AUC low conf | CV AUC length | CV AUC length+switches | Δ AUC [95% CI] | errors caught in top 10% (len / sw / conf) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m, lab in zip(models, labels):
        M = R["models"][m]
        F, C, E = M["flag_auc"], M["flag_cv_logit"], M["flag_err_at_10pct"]
        L.append(f"| {lab} | {F['length'][0]:.3f} | {F['switches'][0]:.3f} | {F['low_conf'][0]:.3f} | {C['length'][0]:.3f} | "
                 f"{C['length+switches'][0]:.3f} | {C['delta_auc'][0]:+.4f} [{C['delta_auc'][1]:+.4f}, {C['delta_auc'][2]:+.4f}] | "
                 f"{100 * E['length']:.0f}% / {100 * E['switches']:.0f}% / {100 * E['low_conf']:.0f}% |")
    open(os.path.join(RES, "tables.md"), "w").write("\n".join(L) + "\n")
    print("wrote figures and results/tables.md")


if __name__ == "__main__":
    main()
