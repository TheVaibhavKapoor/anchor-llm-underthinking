---
title: "Anchor: Can a Reasoning Model's Own Abandoned Answers Fix Underthinking? A Pre-Registered Negative Result"
author: "Vaibhav Kapoor"
abstract: |
  Reasoning models are said to *underthink* hard problems: they abandon promising lines of thought too early and keep switching. Wrong answers come with far more switching [1]. A natural training-free fix is to treat the answers a model held *during* its reasoning as votes, like self-consistency [2] inside a single trace, so that a late wrong switch cannot override an earlier good answer. We pre-registered three hypotheses and tested them on 8,480 public reasoning traces from four small open models (Qwen3-0.6B, 1.7B, 4B and DeepSeek-R1-Distill-Qwen-1.5B) on GSM8K, MATH-500 and AIME, with the model's answer probed every ~128 thinking tokens.
  **H1 is partly supported:** it holds for answer switching but not for hesitation words. Answer switching: on hard problems, traces that end wrong switch answers 2–2.6× as often as traces that end correct (AUC 0.70–0.82). The hesitation-word rate separates them only for R1-Distill. **H2 and H3 fail clearly.** Every trajectory vote is *less* accurate than simply taking the final answer, by 4–12 points on hard problems. A cross-validated gate that votes only on high-churn traces never gains, and loses up to 0.9 points overall (significantly for three of four models). The reason is lopsided: a trace that held a wrong answer at some probe ends right 70–90% of the time, while a trace that held the right answer ends wrong only 1.8–7.3% of the time. About half of hard-problem traces hit the token limit, and switching on hard problems partly reflects that truncation. In small models, changing the answer is mostly how reasoning reaches the right answer, not how it loses it.
  As an exploratory follow-up, churn is a useful label-free warning sign of a wrong answer, but it adds almost nothing beyond trace length (ΔAUC ≤ 0.008), which alone reaches AUC 0.84–0.88. We release all code, tests, the pre-registration and a Colab notebook.
---

# 1. Problem statement

A reasoning model writes a long chain of thought before answering. On hard problems, Wang et al. [1] found that o1-like models often take up a line of reasoning, drop it before it pays off, and jump to another. Their wrong answers contain 418% more thought switches and 225% more tokens than their correct ones. They call this **underthinking**. Su et al. [5] report the matching picture for length: models underthink hard questions, and extra reasoning sometimes turns a correct answer into a wrong one.

If a model really does hold the right answer and then throw it away, the information needed to recover it is already in the trace. That suggests a cheap fix that needs no training, no new samples and no control of decoding: **look at every answer the model held along the way, not just the last one.** We call this idea *Anchor*. The model can explore freely, but a good answer it held for a long time keeps its vote.

The question is whether this works in practice, and the answer matters for anyone serving small reasoning models: if it works, it is free accuracy.

# 2. Hypotheses (pre-registered)

We wrote `paper/PREREGISTRATION.md` before running any answer-selection analysis. *Hard* problems are MATH level 5 and AIME; *easy* problems are GSM8K and MATH levels 1–2.

* **H1 (measurement).** On hard problems, traces that end wrong have more answer switches and a higher hesitation rate than traces that end correct.
* **H2 (method).** On hard problems, a time-weighted vote over the answers held during reasoning is more accurate than the final answer.
* **H3 (deployable rule).** Voting only when a trace has at least *c* answer switches, with *c* chosen by grouped cross-validation, raises held-out accuracy on all problems without lowering easy-problem accuracy by more than 0.5 points.

Everything in §5.4–5.6 was added after we saw the results and is labelled **exploratory**. We report many comparisons (4 models × several selectors and signals) and make no multiple-comparison correction, so single borderline intervals should be read with care.

# 3. Related work

We review five papers in detail in `literature/README.md`.

1. **Underthinking** (Wang et al. [1]). Defines underthinking and the thought-switching penalty (TIP), a decoding-time fix that discourages switch words such as "Alternatively". It counts switches by keywords and uses 32B+ models. We measure switching at the level of *answers*, in small models.
2. **Self-consistency** (Wang et al. [2]). Sample many reasoning paths and take the majority answer. Anchor moves this vote *inside one trace*, which costs nothing, but the votes are not independent.
3. **Compute-optimal test-time scaling** (Snell et al. [3]). The best use of extra compute depends on difficulty. Our gated rule (H3) uses answer churn as a free difficulty signal.
4. **s1 / budget forcing** (Muennighoff et al. [4]). Appending "Wait" makes the model reconsider, and this often helps. That is the opposite view from underthinking, and our data favour it for small models.
5. **Between underthinking and overthinking** (Su et al. [5]). Length and correctness are related non-monotonically, and extra reasoning can lose a correct answer. We track the answer over time *inside* the trace, not just total length.

Our traces come from Liu's "Settled but Still Thinking" study [6], which also reports late correct-to-wrong flips. In our companion study, Enough [7], we used the same traces to study the opposite problem, overthinking.

# 4. Method

## 4.1 Data

We use the 8,480 probed traces released by Liu [6] (commit `021b621`): four models × (500 GSM8K + 500 MATH-500 + 60 AIME 2024/2025 problems) × 2 samples. During generation, the model's current answer was forced out roughly every 128 thinking tokens by appending a `\boxed{` probe. We grade every probe with `math-verify` plus string normalisation, and group probed answers into equivalence classes within each trace. Data is downloaded at run time and not redistributed.

## 4.2 Signals

* **Answer switches**: how many times the probed answer class changes along the trace (probes with no extractable answer are skipped).
* **Hesitation rate**: hesitation markers ("wait", "hmm", "alternatively", …) per 1,000 thinking tokens.

## 4.3 Answer selectors

For each trace, a selector picks one probe, and that probe's answer is graded. Ties break toward the most recent class.

| Selector | Picks the answer class that… |
|---|---|
| `final` | the model ended with (the natural answer, or the forced answer at the token limit) |
| `vote_count` | appeared at the most probes |
| `vote_time` | was held for the most thinking tokens |
| `vote_conf` | has the largest sum of probe probabilities |
| `longest_run` | was held for the longest unbroken stretch |
| `gated(c)` | `vote_time` if switches ≥ *c*, else `final` |

## 4.4 Statistics

All confidence intervals are 95% percentile intervals from 2,000 bootstrap resamples **of problems** (both samples of a problem move together). H2 uses paired differences. For H3, *c* is chosen on four folds to maximise accuracy and evaluated on the fifth, with folds grouped by problem. The pre-registration did not fix the search range for *c*; we used 1–15 before seeing any results. Everything runs on a CPU in about two minutes after grading is cached.

# 5. Results

## 5.1 H1: wrong traces switch much more (supported for switches, not for hesitation)

| Model | wrong / hard | mean switches (correct → wrong) | difference [95% CI] | AUC | hesitation-rate diff [95% CI] |
|---|---|---|---|---|---|
| Qwen3-0.6B | 245 / 388 | 5.4 → 11.4 | +6.0 [4.3, 7.6] | 0.70 | +0.27 [−0.24, 0.75] |
| Qwen3-1.7B | 158 / 388 | 6.3 → 14.3 | +8.0 [5.8, 10.3] | 0.74 | −0.03 [−0.63, 0.57] |
| Qwen3-4B | 98 / 388 | 6.1 → 14.5 | +8.4 [5.5, 11.3] | 0.72 | −0.52 [−1.19, 0.19] |
| R1-Distill-1.5B | 178 / 388 | 6.2 → 16.2 | +10.1 [8.1, 11.9] | 0.82 | +2.59 [1.71, 3.53] |

![Answer switches on hard problems. Wrong traces (coral) have a long tail of switching.](figures/fig1_switches.png)

Wang et al.'s finding carries over to small models when measured on answers: wrong traces switch 2–2.6× as often. Hesitation *words* per token do not separate wrong from correct in any Qwen3 model; only R1-Distill shows the effect. H1 is therefore **partly supported**: it holds for switches but fails for hesitation rate in three of four models.

**Truncation confound (exploratory).** 43–54% of hard-problem traces hit the generation limit, and truncated traces make up 46–66% of all wrong final answers. Truncated traces are long, and long traces have more probes and therefore more chances to switch. Two checks separate the effects. First, on hard problems the switch *rate* (switches per probe) separates wrong from right much less well than the raw count: AUC 0.46, 0.61, 0.64 and 0.56. Second, on hard traces that were *not* truncated, wrong traces still switch more (4.8 → 7.4, 5.4 → 8.4, 4.6 → 9.8 and 5.7 → 9.0), with AUC 0.66 [0.56, 0.75] for Qwen3-0.6B, 0.62 [0.49, 0.77] for 1.7B, 0.61 [0.11, 0.99] for 4B (only 5 wrong traces) and 0.68 [0.58, 0.79] for R1-Distill. So the H1 effect is real but weaker than the headline AUCs suggest. Much of it is "wrong traces run out of budget", not "wrong traces dither more per token".

## 5.2 H2: voting over the trajectory hurts (not supported)

| Model | final answer acc. (hard) | vote (count) | vote (time) | vote (confidence) | longest run |
|---|---|---|---|---|---|
| Qwen3-0.6B | 36.9% | −9.3 [−12.9, −5.7] | −9.5 [−13.1, −5.9] | −5.4 [−8.5, −2.3] | −8.2 [−11.9, −4.4] |
| Qwen3-1.7B | 59.3% | −6.7 [−9.5, −3.9] | −6.7 [−9.5, −3.9] | −5.9 [−8.8, −3.4] | −5.9 [−8.8, −3.4] |
| Qwen3-4B | 74.7% | −10.3 [−13.9, −6.7] | −11.6 [−15.5, −8.0] | −4.6 [−7.7, −1.8] | −7.7 [−11.1, −4.9] |
| R1-Distill-1.5B | 54.1% | −8.2 [−12.1, −4.6] | −8.8 [−12.6, −4.9] | −3.9 [−6.7, −1.0] | −7.7 [−11.3, −4.1] |

Values are accuracy differences from the final answer, in points [95% CI].

![Every trajectory selector is less accurate than the final answer on hard problems, for every model.](figures/fig2_voting.png)

All 16 comparisons are negative, and every confidence interval excludes zero. The pre-registered selector, `vote_time`, loses 6.7–11.6 points. A milder exploratory variant that votes only over the last three probes (`vote_last3`) loses less, but it still never wins: −1.5 [−3.9, +0.5], −1.5 [−3.4, 0.0], −0.5 [−1.3, 0.0] and −2.8 [−4.6, −1.3] points on hard problems, and −0.8 to −2.8 points over all problems (every CI below zero). Over all problems the picture is the same: `vote_time` scores 63.2%, 82.5%, 87.8% and 76.7% against 71.7%, 86.4%, 92.0% and 82.1% for the final answer.

## 5.3 H3: gating by churn does not rescue it (not supported)

| Model | *c* chosen per fold | all problems | easy | hard |
|---|---|---|---|---|
| Qwen3-0.6B | 15, 15, 15, 15, 14 | −0.5 [−0.9, −0.1] | −0.3 [−0.6, −0.1] | −0.3 [−1.8, +1.0] |
| Qwen3-1.7B | 15, 15, 15, 14, 15 | −0.6 [−1.0, −0.2] | 0.0 [−0.3, +0.3] | −1.8 [−3.4, −0.5] |
| Qwen3-4B | 15, 15, 15, 15, 15 | −0.9 [−1.4, −0.4] | −0.2 [−0.4, 0.0] | −3.1 [−5.2, −1.3] |
| R1-Distill-1.5B | 15, 15, 15, 15, 15 | −0.2 [−0.6, +0.2] | −0.2 [−0.5, +0.2] | −0.3 [−1.5, +1.0] |

Cross-validation pushes *c* to the top of its range, which means "vote as rarely as possible". Even then, held-out accuracy falls. The easy-problem guard holds (no loss larger than 0.5 points), but the main claim, a gain over the final answer, fails for all four models. Had the range included "never vote", the rule would simply have turned itself off.

## 5.4 Why it fails: models recover far more often than they abandon (exploratory)

How often does a trace hold the right answer at some probe and end wrong ("abandoned")? How often does it hold a wrong answer and end right ("recovered")?

| Model | recovered (GSM8K / MATH L5 / AIME) | abandoned (GSM8K / MATH L5 / AIME) |
|---|---|---|
| Qwen3-0.6B | 73.5% / 48.5% / 10.8% | 4.1% / 11.6% / 2.5% |
| Qwen3-1.7B | 81.3% / 71.6% / 28.3% | 3.0% / 2.2% / 1.7% |
| Qwen3-4B | 73.0% / 77.2% / 51.7% | 1.9% / 2.6% / 3.3% |
| R1-Distill-1.5B | 76.0% / 64.2% / 25.8% | 5.3% / 7.8% / 3.3% |

Pooled over all problems, recovery is 12–43 times as common as abandonment (65.5% vs 5.6% for Qwen3-0.6B, 75.8% vs 2.6% for 1.7B, 72.5% vs 1.7% for 4B, 71.2% vs 5.0% for R1-Distill). Even in the worst cell, Qwen3-0.6B on MATH level 5, recovery is 4 times as common. These shares have different denominators, so the conditional rates are the fairer comparison. Given that a trace held a wrong answer at some probe, it ends right 69.8%, 84.8%, 90.0% and 79.9% of the time. Given that it held the right answer, it ends wrong only 7.3%, 3.0%, 1.8% and 5.7% of the time. Much of the "recovery" happens at the first few probes. If wrong answers at the first three probes are ignored, the share of traces that recover falls to 32–38%. That is still 6–22 times the abandonment rate. Early probes catch the model mid-computation: it gives a provisional or guessed answer, then works toward the right one. A vote over the trajectory counts those early guesses, so it drags a correct final answer back toward a wrong early one far more often than it rescues an abandoned correct one. The upper bound confirms how little room there is: picking *any* correct probe would add at most 12 points over the final answer, and mostly under 6 (Table 4 in `results/tables.md`), and an oracle is needed to find it.

So the underthinking pattern (wrong traces switch a lot) is real, but the reverse inference fails. Switching does not mean the model *had* the answer and lost it. Mostly it means the model never found it.

## 5.5 Switching as a warning sign, and why length is enough (exploratory)

If churn marks traces that never found the answer, it might still be useful for *abstention*: flag the answer as unreliable. We compared three label-free signals for predicting a wrong final answer over all problems:

| Model | AUC: length | AUC: switches | AUC: low final confidence | CV AUC: length + switches | Δ vs length alone [95% CI] |
|---|---|---|---|---|---|
| Qwen3-0.6B | 0.840 | 0.737 | 0.744 | 0.839 | +0.001 [−0.001, +0.003] |
| Qwen3-1.7B | 0.883 | 0.810 | 0.746 | 0.884 | +0.005 [−0.002, +0.012] |
| Qwen3-4B | 0.875 | 0.765 | 0.682 | 0.873 | +0.001 [−0.007, +0.010] |
| R1-Distill-1.5B | 0.881 | 0.829 | 0.730 | 0.887 | +0.008 [+0.001, +0.015] |

![How well each label-free signal flags a wrong final answer. Plain trace length is the strongest; adding switches barely helps.](figures/fig3_flags.png)

Switching beats the model's own final-answer confidence for three models (paired AUC difference +0.06 [0.01, 0.12], +0.08 [0.01, 0.16] and +0.10 [0.06, 0.14]); for Qwen3-0.6B the two are tied (−0.01 [−0.04, +0.03]). But **simple trace length is better still**, and a cross-validated logistic model that adds switches to length gains at most 0.008 AUC (significant only for R1-Distill). Abstaining on the 10% longest traces would catch 30–59% of all errors. In these traces, churn is largely a proxy for length. The ordering survives when truncated traces are removed: on non-truncated traces, length still has the highest AUC (0.75, 0.77, 0.74, 0.79), above switches (0.66, 0.74, 0.66, 0.71). Ranking AUC alone does not describe an abstention policy; a full risk–coverage analysis is left for future work.

# 6. Discussion

**What we learned.** In small open reasoning models, the final answer is already the best label-free choice among the answers in a trace. The underthinking signature is easy to reproduce, but it does not point to recoverable answers. This fits s1's view [4] that reconsidering usually helps. It also suggests that keyword-level fixes such as TIP [1] should be checked carefully on small models: if most switches are recoveries, penalising them may cost accuracy.

**What would change the conclusion.** (i) Larger models, whose early answers may more often be right. (ii) Probes placed at the end of each "thought" rather than every 128 tokens, so that votes count finished attempts and not partial computations. (iii) Voting across several samples *and* their trajectories, which mixes independent evidence with within-trace evidence. All three are open, and the code supports them.

**Practical advice.** Do not vote over a single trace's intermediate answers. If you need a cheap "this answer may be wrong" flag for a small reasoning model, use thinking length first. Answer churn is a reasonable second signal, but expect it to add little.

# 7. Limitations

* Two samples per problem, four small models (0.6B–4B), and math only. AIME has just 60 problems, so its numbers are noisy.
* Probing every ~128 tokens is coarse and may catch half-finished calculations. That cost is part of why voting fails, and a different probe schedule might behave differently.
* The *c* range for H3 (1–15) was not written in the pre-registration. We chose it before seeing results. The no-gain conclusion is robust to it: cross-validation picks the top of the range, so a wider range could only move the rule closer to "never vote". The size of the small loss does depend on the range.
* About half of hard-problem traces are truncated at the generation limit (§5.1). This inflates switch counts on hard problems, and their final answer is a forced one.
* Section 5.4–5.5 analyses, the truncation analysis in §5.1 and `vote_last3` are post hoc. The length-versus-switches comparison is in-sample for single signals and cross-validated only for the combined model.
* Probes were inserted during generation by the data's authors. Forcing an answer might itself change later reasoning, which we cannot separate here.

# 8. Conclusion

We tested a simple, appealing fix for underthinking, letting a model's earlier answers vote, and pre-registered the test. It fails clearly and consistently: the final answer beats every trajectory vote by 4–12 points on hard problems, and a churn gate cannot recover a gain. Even voting over just the last three probes loses. The underlying reason is a measurement worth keeping: small reasoning models revise wrong answers into right ones 12–43 times as often as they abandon right ones. Answer churn is a real symptom of a failing trace, but plain length is as good a symptom. Negative results like this one are cheap to miss and expensive to rediscover, so we release everything needed to check them.

# References

[1] Y. Wang et al. *Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs.* arXiv:2501.18585, 2025. Published at NeurIPS 2025 as *... On the Underthinking of Long Reasoning Models*.

[2] X. Wang et al. *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR 2023. arXiv:2203.11171.

[3] C. Snell, J. Lee, K. Xu, A. Kumar. *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters.* ICLR 2025. arXiv:2408.03314.

[4] N. Muennighoff et al. *s1: Simple test-time scaling.* EMNLP 2025. arXiv:2501.19393.

[5] J. Su, J. Healey, P. Nakov, C. Cardie. *Between Underthinking and Overthinking: An Empirical Study of Reasoning Length and correctness in LLMs.* arXiv:2505.00127, 2025.

[6] X. Liu. *Settled but Still Thinking* (reasoning traces of small LRMs). github.com/bob0612/small-lrm-overthinking, 2026. Code and data repository, not peer-reviewed.

[7] V. Kapoor. *Enough: How Much Do Small Reasoning Models Overthink, and Can a Churn-Adaptive Stopping Rule Fix It?* github.com/TheVaibhavKapoor/enough-llm-overthinking, 2026.
