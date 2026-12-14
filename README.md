<p align="center">
  <img src="assets/logo.svg" alt="Anchor" width="560">
</p>

<p align="center">
  <b>Reasoning models switch answers a lot on hard problems. Do they throw away the right one?<br>A pre-registered test on 8,480 traces says: almost never. Keep the final answer.</b>
</p>

<p align="center">
  <a href="paper/paper.pdf"><img alt="Paper" src="https://img.shields.io/badge/paper-PDF-2A9D8F"></a>
  <a href="https://colab.research.google.com/github/TheVaibhavKapoor/anchor-llm-underthinking/blob/main/notebooks/anchor_colab_demo.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="paper/PREREGISTRATION.md"><img alt="Pre-registered" src="https://img.shields.io/badge/hypotheses-pre--registered-E76F51"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-0E1B2E">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-1F3A5F">
  <img alt="Tests" src="https://img.shields.io/badge/tests-11%20passing-2EA043">
</p>

<p align="center">
  <a href="assets/anchor-explainer.mp4"><img src="assets/anchor-explainer.jpg" width="720" alt="Watch the narrated explainer"></a><br>
  <sub>▶ <a href="assets/anchor-explainer.mp4">Watch the narrated explainer (91 s)</a> · <a href="assets/anchor-teaser.mp4">34-second teaser</a></sub>
</p>

---

## Use it now: send only the hard requests to the big model

The paper's fix (voting) failed, but its warning sign works: long thinking means a likely wrong answer. `anchor-cascade` lets a small reasoning model answer under a length cap and escalates to a bigger model only when the cap is hit. You fit the cap without labels, from your own prompts and a target escalation rate.

```bash
anchor-cascade collect prompts.txt --small Qwen/Qwen3-1.7B --small-url http://localhost:8000/v1
anchor-cascade fit lengths.jsonl --rate 0.2
anchor-cascade run "question" --small ... --big Qwen/Qwen3-4B --big-url http://localhost:8001/v1
```

On the public traces (exploratory, held-out folds), escalating 20% of problems to Qwen3-4B recovered **51–81% of the 4B's accuracy gain** while the 4B processed **56–60% fewer tokens**. That beat random escalation by 3–6 points (all CIs above 0) and low-confidence escalation on every model. The small models think about as long as the 4B, so the saving comes from cheaper tokens, not fewer. Details and the measured vs not-measured split: [`setup/README.md`](setup/README.md). Agents follow [`AGENTS.md`](AGENTS.md).

## The problem: underthinking

On hard problems, reasoning LLMs often start a promising line of thought, drop it, and jump to another. Wang et al. found that wrong answers from o1-like models contain **418% more thought switches** than correct ones. If a model really does find the right answer and then abandon it, that answer is still in the trace, and you could get it back for free.

**Anchor** tests that idea: let every answer the model held while thinking vote, like self-consistency inside a single trace, so that a late wrong switch can't override a good earlier answer.

This is problem **#2** in my series on 100 open problems in AI (problem #1: [Enough](https://github.com/TheVaibhavKapoor/enough-llm-overthinking), on overthinking).

## What we found

We wrote down three hypotheses **before** running the analysis ([pre-registration](paper/PREREGISTRATION.md)) and tested them on **8,480 public reasoning traces** from Qwen3-0.6B, 1.7B, 4B and DeepSeek-R1-Distill-Qwen-1.5B on GSM8K, MATH-500 and AIME. Each trace has the model's current answer probed every ~128 thinking tokens.

| | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B | R1-Distill-1.5B |
|---|---|---|---|---|
| **H1** Answer switches on hard problems, correct → wrong traces | 5.4 → 11.4 | 6.3 → 14.3 | 6.1 → 14.5 | 6.2 → 16.2 |
| **H2** Time-weighted trajectory vote vs final answer (hard, points) | **−9.5** | **−6.7** | **−11.6** | **−8.8** |
| **H3** Churn-gated vote vs final answer (all problems, held out) | −0.4 | −0.6 | −0.9 | −0.2 |
| Traces that held a wrong answer, then **recovered** | 66% | 76% | 73% | 71% |
| Traces that held the right answer, then **abandoned** it | 5.6% | 2.6% | 1.7% | 5.0% |

* ◐ **H1 partly holds.** Wrong traces switch answers 2–2.6× as often (AUC 0.70–0.82). Counting hesitation words ("wait", "hmm") does *not* separate them, except in R1-Distill. About half of hard traces hit the token limit, which inflates switching; on non-truncated traces the effect is weaker (AUC 0.61–0.68) but still there.
* ❌ **H2 fails.** All four voting schemes are worse than the final answer on every model, by 4–12 points on hard problems. Every 95% CI excludes zero.
* ❌ **H3 fails.** Voting only on high-churn traces still loses accuracy; cross-validation pushes the gate as far toward "never vote" as it can go.
* 🔍 **Why:** a trace that held a wrong answer ends right **70–90%** of the time; one that held the right answer ends wrong only **1.8–7.3%** of the time. Early probes catch half-finished work, and voting brings those guesses back.
* 🔍 **Exploratory:** answer churn is a good warning sign of a wrong answer, better than the model's own confidence for three of four models (tied for Qwen3-0.6B). But **plain thinking length is better still** (AUC 0.84–0.88), and adding churn on top gains ≤ 0.008 AUC.

**Takeaway for practitioners:** don't vote over one trace's intermediate answers. If you want a cheap "this might be wrong" flag for a small reasoning model, start with thinking length.

Full details, with confidence intervals, are in the [paper](paper/paper.pdf) ([markdown](paper/paper.md)).

<p align="center"><img src="paper/figures/fig2_voting.png" width="720" alt="Every trajectory vote is less accurate than the final answer"></p>

## Use it

The analysis code works on any probed traces. For live generation there is a small online monitor:

```python
from anchor.monitor import TrajectoryMonitor

mon = TrajectoryMonitor()
while thinking:
    text += generate(128)                          # 128 more thinking tokens
    mon.update(probe(text), n_thinking_tokens)     # "</think> ... \boxed{" + short greedy decode
answer = mon.final_answer                          # keep the final answer: the paper's main result
if mon.risk(length_threshold=6000):                # calibrate on your own model
    print(f"low trust: {mon.switches} answer switches, {mon.length} tokens")
```

Offline, on a set of traces:

```python
from anchor import data, traces, select
ts = traces.load({"qwen3-1.7b": data.fetch("qwen3-1.7b")})
sw = select.switches(ts)                                 # answer switches per trace
acc = select.correct(ts, select.vote_time(ts)).mean()    # try any selector
```

## Reproduce every number (CPU, ~2 minutes)

```bash
git clone https://github.com/TheVaibhavKapoor/anchor-llm-underthinking
cd anchor-llm-underthinking
pip install -r requirements.txt
python -m pytest -q tests                  # 11 tests
python scripts/run_experiments.py          # downloads the traces, writes results/results.json
python scripts/make_figures.py             # paper/figures/*.png and results/tables.md
```

To watch answer switching live on a free GPU, open the [Colab notebook](notebooks/anchor_colab_demo.ipynb). It runs Qwen3-0.6B, probes its answer as it thinks, and compares the final answer with the trajectory vote. *(Not yet run end to end by the author; the paper's numbers come from the offline scripts.)*

## Repository

```
anchor/          traces.py (loading, grading, answer classes), select.py (selectors), monitor.py (online), stats.py
scripts/         run_experiments.py, make_figures.py
paper/           paper.md / .pdf, PREREGISTRATION.md, figures/
literature/      review of 5 key papers on underthinking
results/         results.json, tables.md
notebooks/       Colab demo
video/           script and source for the explainer video
```

## Data

The traces come from Liu Xuanzhi's [*Settled but Still Thinking*](https://github.com/bob0612/small-lrm-overthinking) study (commit `021b621`). They have no licence, so this repository downloads them at run time and does not redistribute them. Please cite that work if you use them.

## Citation

```bibtex
@misc{kapoor2026anchor,
  title  = {Anchor: Can a Reasoning Model's Own Abandoned Answers Fix Underthinking? A Pre-Registered Negative Result},
  author = {Kapoor, Vaibhav},
  year   = {2026},
  url    = {https://github.com/TheVaibhavKapoor/anchor-llm-underthinking}
}
```

MIT licence. Part of a series working through 100 open problems in AI, one at a time.
