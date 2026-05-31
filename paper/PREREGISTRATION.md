# Pre-registration: Anchor

Written before any analysis of answer selection was run on the traces. Anything not listed here is reported as exploratory.

## Data
8,480 probed reasoning traces released by Liu (2026), github.com/bob0612/small-lrm-overthinking, commit `021b621`: Qwen3-0.6B, 1.7B, 4B and DeepSeek-R1-Distill-Qwen-1.5B on 500 GSM8K problems, MATH-500, and AIME 2024+2025, with 2 samples per problem. Hard problems = MATH level 5 and AIME. A trace's *answer switches* = how many times its probed answer class changes. Its *hesitation rate* = hesitation markers per 1,000 thinking tokens at the end of thinking.

## Hypotheses
* **H1 (measurement).** On hard problems, traces that end wrong have more answer switches and a higher hesitation rate than traces that end correct. Test: difference in means with a problem-level bootstrap 95% CI, per model, and the AUC of switches for predicting a wrong final answer.
* **H2 (method).** On hard problems, a time-weighted vote over the answers held during reasoning ("trajectory vote") is more accurate than the final answer. Test: paired accuracy difference, problem-level bootstrap 95% CI, per model.
* **H3 (deployable rule).** A gated rule that uses the trajectory vote only when the trace has at least `c` answer switches (with `c` chosen by 5-fold cross-validation, grouped by problem, to maximise training accuracy) raises held-out accuracy over the final answer on all problems combined, without lowering it on easy problems (GSM8K, MATH levels 1–2) by more than 0.5 points.

## Answer selectors compared
`final` (the natural answer, or the forced answer when the trace hit the token limit), `vote_count` (most frequent class), `vote_time` (classes weighted by the thinking tokens each was held), `vote_conf` (weighted by probe probability), `longest_run` (class held for the longest unbroken stretch), `gated_time` (H3). Ties break toward the most recent class. Probes with no extractable answer are ignored.

## Not planned in advance
Any other selector, threshold family, or subset split is exploratory and will be labelled as such.
