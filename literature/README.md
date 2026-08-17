# Literature Review: Underthinking in Reasoning Models

Project: **Anchor**: an offline study of answer switching ("underthinking") in small open reasoning models, and a training-free fix called trajectory voting.

This review covers five papers. For each one we give the citation, a short summary, key findings with numbers, the method, limitations, and how it relates to our work. Titles, authors, years and arXiv IDs were checked with web search in December 2026. arxiv.org itself could not be reached from our environment, so numbers come from abstracts and search summaries. Any figure we could not confirm is marked **(unverified)**.

**Our setup, in brief.** We use 8,480 public reasoning traces from four small open models (Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, DeepSeek-R1-Distill-Qwen-1.5B) on GSM8K, MATH-500 and AIME. About every 128 thinking tokens we probe the model's current answer. We ask two things:
(a) On hard problems, do wrong answers come with more answer switching and hesitation?
(b) Does **trajectory voting** help? Instead of the final answer, we take a time-weighted vote over every answer the model held while reasoning, optionally only when the answer changed a lot. This is like self-consistency inside a single trace, and it costs no extra generation.

---

## 1. Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs

**Citation.** Yue Wang, Qiuzhi Liu, Jiahao Xu, Tian Liang, Xingyu Chen, Zhiwei He, Linfeng Song, Dian Yu, Juntao Li, Zhuosheng Zhang, Rui Wang, Zhaopeng Tu, Haitao Mi, Dong Yu. *Thoughts Are All Over the Place: On the Underthinking of o1-Like LLMs.* arXiv:2501.18585, 2025. https://arxiv.org/abs/2501.18585
(Lead author and "13 co-authors" confirmed. The full author list beyond the first author is from memory and is **(unverified)**. A later version appeared at NeurIPS 2025 as *"Thoughts Are All Over the Place: On the Underthinking of Long Reasoning Models."* Code: github.com/wangyuenlp/underthinking.)

**Summary.** This paper named the problem we study. It shows that o1-like models (QwQ-32B-Preview, DeepSeek-R1) often switch between lines of thought too early on hard problems. They drop approaches that may have led to a correct answer and produce long, scattered outputs. The authors give a metric for this, the "underthinking score", and a decoding-time fix, the thought switching penalty (TIP). TIP improves accuracy without any fine-tuning.

**Key findings.**
- On average, o1-like models use **225% more tokens** on incorrect responses than on correct ones, driven by **418% more frequent thought switching** (from the abstract).
- Incorrect responses often contain an early thought that was on the right track and was then abandoned.
- With TIP, QwQ-32B-Preview's AIME2024 Pass@1 reportedly rose from **38.3% to 44.1%** (secondary summary, **(unverified)**).
- With TIP, DeepSeek-R1's thought-switching count on AIME2024 reportedly fell from **13.8 to 5.7** (**(unverified)**).
- In v2, TIP still helps when combined with best-of-N methods such as self-consistency. One summary reports AIME2024 Pass@4 rising from **43.7% to 51.4%** (**(unverified)**).

**Method.** Test sets were MATH500, GPQA Diamond and AIME2024. Thought switches are found by marker tokens such as "Alternatively". An LLM judge rates whether each abandoned thought could have led to a correct answer. The underthinking score measures how much of an incorrect response comes after the first promising thought, i.e. wasted tokens. TIP lowers the logits of thought-switch tokens for a set window of the thought, so the model stays on its current line of reasoning longer.

**Limitations.** Switches are found by surface tokens, which miss implicit switches and can flag harmless ones. "Promising thought" relies on an LLM judge. Experiments use large (32B+) models. TIP changes decoding, so it needs control of generation, and its penalty strength and window must be tuned. The paper says little about switching between *answers*, as opposed to *approaches*.

**How it relates to our work.** This is our main motivation. We test whether its central claim (wrong answers come with more switching) holds for **small** open models. We measure switching at the level of **answers** found by periodic probing, not keyword markers. TIP prevents switching while decoding. Our trajectory voting is a post-hoc alternative: it keeps the scattered trace and recovers the answers the model abandoned. It needs no change to decoding and can be applied to traces that already exist.

---

## 2. Self-Consistency Improves Chain of Thought Reasoning in Language Models

**Citation.** Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Chi, Sharan Narang, Aakanksha Chowdhery, Denny Zhou. *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* arXiv:2203.11171, 2022; ICLR 2023. https://arxiv.org/abs/2203.11171

**Summary.** Self-consistency replaces greedy chain-of-thought decoding with a "sample and vote" approach. It samples many reasoning paths and returns the most common final answer, i.e. marginalising over reasoning paths. The intuition is that a hard problem can be solved in several ways, and correct paths tend to agree on the answer more than wrong ones. It needs no training, verifier or extra model, and it gave large gains on arithmetic and commonsense benchmarks.

**Key findings.**
- Gains over chain-of-thought prompting (final abstract): **GSM8K +17.9%, SVAMP +11.0%, AQuA +12.2%, StrategyQA +6.4%, ARC-challenge +3.9%**.
- With PaLM-540B, GSM8K accuracy went from **56.5% to 74.4%**.
- Gains increase with the number of sampled paths and level off after a few dozen samples.
- Agreement among samples tracks accuracy, so it can serve as a rough confidence signal.

**Method.** Prompt with few-shot chain of thought. Sample N reasoning paths (e.g. with temperature sampling; up to 40 in the paper). Parse each final answer and take a plurality vote. The paper found unweighted voting works about as well as probability-weighted voting.

**Limitations.** Cost grows linearly with the number of samples. It needs answers that can be compared exactly, so it fits math and multiple choice better than open-ended text. It cannot help when the model is consistently wrong. It was designed for short CoT models, before long "thinking" traces.

**How it relates to our work.** Trajectory voting is self-consistency moved **inside one trace**. The "samples" are the intermediate answers the model held at each probe, not independent generations. This removes the N-times cost. But the votes are not independent: later answers depend on earlier ones. We use time weighting to account for this. We do not run a multi-sample self-consistency comparison: the traces have only two samples per problem, too few for a meaningful majority vote.

---

## 3. Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters

**Citation.** Charlie Snell, Jaehoon Lee, Kelvin Xu, Aviral Kumar. *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters.* arXiv:2408.03314, 2024. https://arxiv.org/abs/2408.03314
(Published at ICLR 2025 as *"Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning."*)

**Summary.** The paper asks how to spend a fixed inference budget. It compares two ways of using extra test-time compute: searching against a process reward model (verifier), and having the model revise its own answer step by step. Which works best depends heavily on problem difficulty. A "compute-optimal" strategy that picks the method per prompt, based on estimated difficulty, beats fixed strategies. On problems the small model can sometimes solve, extra test-time compute can beat a much larger model.

**Key findings.**
- Compute-optimal allocation is **more than 4x more efficient** than a best-of-N baseline.
- In a FLOPs-matched comparison, a smaller model with extra test-time compute can **beat a 14x larger model** on problems where the small model already has a non-trivial success rate.
- On the hardest problems, extra pretraining/parameters remain more useful than extra test-time compute.
- Sequential revisions do better on easier problems. Parallel sampling/search does better on harder ones.

**Method.** Experiments on MATH with PaLM 2 models fine-tuned for revision and for verification (PRM). Questions are put into difficulty bins by the base model's pass rate. Best-of-N, beam search and lookahead search against a PRM are compared with sequential self-revision, sweeping how compute is split.

**Limitations.** The models predate long-CoT reasoning models. The work uses only MATH and only PaLM 2. Compute-optimal allocation needs a difficulty estimate, which itself costs compute. The setup needs trained verifiers or revision models.

**How it relates to our work.** It sets up the idea that test-time compute should depend on difficulty. Our gated variant applies trajectory voting **only when the answer has churned a lot**. This is a cheap, per-trace version of that idea: churn acts as a free difficulty/uncertainty signal. Unlike Snell et al., we use no extra compute and no verifier; we reuse what the trace already contains.

---

## 4. s1: Simple test-time scaling

**Citation.** Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candès, Tatsunori Hashimoto. *s1: Simple test-time scaling.* arXiv:2501.19393, 2025. https://arxiv.org/abs/2501.19393
(Published at EMNLP 2025. The full author list is from memory and is **(unverified)**; first author and title are confirmed. Code: github.com/simplescaling/s1.)

**Summary.** s1 shows that strong reasoning and test-time scaling can come from a very small recipe. The authors fine-tune Qwen2.5-32B-Instruct on s1K, a set of 1,000 hard, diverse, high-quality questions with reasoning traces. They then introduce "budget forcing" to control thinking length at test time. To stop thinking early, they force the end-of-thinking token. To make the model think longer, they suppress that token and append "Wait", which often makes the model re-check and fix its answer.

**Key findings.**
- With budget forcing, s1-32B goes from **50% to 57% on AIME24** (abstract), beyond its performance without intervention.
- Training takes **26 minutes on 16 H100 GPUs**.
- s1K is picked from a larger pool on three criteria, **difficulty, diversity and quality**, each supported by ablations.
- Accuracy rises with more forced thinking but eventually levels off; too many "Wait"s can lead to repetitive loops (**(unverified)** as a quantified claim).

**Method.** Supervised fine-tuning on s1K, then budget forcing at decoding: a maximum token budget (forced stop) and a minimum (appending "Wait" when the model tries to stop). Results are reported on AIME24, MATH500 and GPQA Diamond, along with test-time scaling curves.

**Limitations.** Budget forcing is a blunt control; it does not choose *when* more thinking helps. Gains level off and can reverse. It is shown mostly on a single 32B model. "Wait" pushes the model to reconsider, which may cause the switching away from correct answers that our work measures.

**How it relates to our work.** s1 treats "think longer / reconsider" as helpful. Underthinking work shows reconsidering can also throw away correct answers. Trajectory voting fits between the two: a model can reconsider freely while we keep a record of every answer it held, so a late, wrong switch does not have to win. Our probes (forcing a short answer every ~128 tokens) are similar to budget forcing's early stop, used here as a measuring tool, not a decoding policy.

---

## 5. Between Underthinking and Overthinking: An Empirical Study of Reasoning Length and correctness in LLMs

**Citation.** Jinyan Su, Jennifer Healey, Preslav Nakov, Claire Cardie. *Between Underthinking and Overthinking: An Empirical Study of Reasoning Length and correctness in LLMs.* arXiv:2505.00127, 2025. https://arxiv.org/abs/2505.00127
(Title and authors confirmed. Note the lower-case "correctness" and the trailing "in LLMs" in the official title. Affiliations: Cornell, Adobe Research, MBZUAI.)

**Summary.** This is an empirical study of how reasoning length relates to correctness, at the level of single samples and whole questions. It finds that models are poorly calibrated on length. They tend to overthink easy problems and underthink hard ones, not extending reasoning when it is most needed. Longer outputs are not reliably better: past some point, extra reasoning can turn a correct answer into a wrong one or hit the token limit. The authors also show that preference tuning towards shorter answers, using only unlabeled data, cuts length a lot while keeping accuracy fairly strong.

**Key findings.**
- The link between length and accuracy is **non-monotonic**: more reasoning helps up to a point, then hurts.
- Too much reasoning can **turn an initially correct answer into an incorrect one**, or run past the maximum token length.
- Models **fail to adjust reasoning length to problem difficulty** (overthink easy questions, underthink hard ones).
- Preference optimisation towards shorter responses, **without ground-truth labels**, cuts token length while keeping accuracy relatively strong. The exact size of the reduction is **(unverified)**.
- Models: small distilled reasoning models (e.g. DeepSeek-R1-Distill-Qwen-1.5B, DeepScaleR-1.5B-Preview) on GSM8K and MATH (**(unverified)**).

**Method.** Sample many responses per question and analyse correctness against length, both within a question (sample level) and across questions grouped by difficulty (question level). Then fine-tune with a length-based preference objective (shorter preferred) on unlabeled data, and measure the accuracy/length trade-off.

**Limitations.** The analysis is correlational. It is limited to math benchmarks and small models. It looks at total length, not at what happens *within* the trace (e.g. when the answer changes). The length-preference fix needs training.

**How it relates to our work.** It is the closest to ours in scale (small models, GSM8K/MATH) and supports our hypothesis that hard problems are where reasoning goes wrong. Its finding that a correct answer can be lost through extra reasoning is exactly the failure trajectory voting is meant to undo. We go further by tracking the **answer over time inside the trace**, not just total length, and our fix is **training-free**.

---

## Other related work (briefly)

- **Liu Xuanzhi, "Settled but Still Thinking"** (github.com/bob0612/small-lrm-overthinking, 2026). The source of our reasoning traces. It studies "flips", where a small reasoning model reaches a correct answer and then changes to a wrong one.
- **Our earlier project, "Enough"** (github.com/TheVaibhavKapoor/enough-llm-overthinking, 2026). Studies overthinking and early stopping on the same traces, i.e. when a model could stop because its answer has already settled.

---

## Gap we address

1. **Small open models.** Underthinking has mainly been shown on large models (QwQ-32B, DeepSeek-R1). We test whether the "wrong answers switch more" pattern holds for 0.6B-4B models, which are cheap to run and where instability may be worse.
2. **Answer-level, time-resolved measurement.** Earlier work counts switching keywords ("Alternatively") or measures total length. We probe the model's actual answer every ~128 tokens. This gives a direct path of answer changes and hesitation for each trace.
3. **A training-free, zero-extra-cost fix.** TIP needs control of decoding, s1 needs fine-tuning and budget control, Su et al. need preference tuning, and self-consistency costs N generations. Trajectory voting works offline on one existing trace and reuses answers the model already produced.
4. **Bringing together underthinking and overthinking.** Together with "Settled but Still Thinking" (flips) and "Enough" (early stopping), Anchor treats the trace as a series of answers over time. Overthinking means staying after the answer has settled; underthinking means leaving a good answer too soon. Both can be handled by looking at the whole series rather than only the last answer.

**Outcome (added after the experiments).** Point 1 held: wrong traces switch answers 2–2.6× as often in small models too. Point 3 did not: trajectory voting was worse than the final answer for every model, because small models turn wrong answers into right ones far more often than the reverse. See `paper/paper.md`, §5.

---

## BibTeX

```bibtex
@article{wang2025thoughts,
  title   = {Thoughts Are All Over the Place: On the Underthinking of o1-Like {LLMs}},
  author  = {Wang, Yue and Liu, Qiuzhi and Xu, Jiahao and Liang, Tian and Chen, Xingyu and He, Zhiwei and Song, Linfeng and Yu, Dian and Li, Juntao and Zhang, Zhuosheng and Wang, Rui and Tu, Zhaopeng and Mi, Haitao and Yu, Dong},
  journal = {arXiv preprint arXiv:2501.18585},
  year    = {2025}
}

@inproceedings{wang2023selfconsistency,
  title     = {Self-Consistency Improves Chain of Thought Reasoning in Language Models},
  author    = {Wang, Xuezhi and Wei, Jason and Schuurmans, Dale and Le, Quoc and Chi, Ed and Narang, Sharan and Chowdhery, Aakanksha and Zhou, Denny},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  note      = {arXiv:2203.11171}
}

@inproceedings{snell2024scaling,
  title   = {Scaling {LLM} Test-Time Compute Optimally can be More Effective than Scaling Model Parameters},
  author  = {Snell, Charlie and Lee, Jaehoon and Xu, Kelvin and Kumar, Aviral},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year    = {2025},
  note    = {arXiv:2408.03314}
}

@inproceedings{muennighoff2025s1,
  title   = {s1: Simple test-time scaling},
  author  = {Muennighoff, Niklas and Yang, Zitong and Shi, Weijia and Li, Xiang Lisa and Fei-Fei, Li and Hajishirzi, Hannaneh and Zettlemoyer, Luke and Liang, Percy and Cand{\`e}s, Emmanuel and Hashimoto, Tatsunori},
  booktitle = {Proceedings of EMNLP},
  year    = {2025},
  note    = {arXiv:2501.19393}
}

@article{su2025between,
  title   = {Between Underthinking and Overthinking: An Empirical Study of Reasoning Length and correctness in {LLMs}},
  author  = {Su, Jinyan and Healey, Jennifer and Nakov, Preslav and Cardie, Claire},
  journal = {arXiv preprint arXiv:2505.00127},
  year    = {2025}
}

@misc{liu2026settled,
  title        = {Settled but Still Thinking},
  author       = {Liu, Xuanzhi},
  year         = {2026},
  howpublished = {\url{https://github.com/bob0612/small-lrm-overthinking}}
}

@misc{kapoor2026enough,
  title        = {Enough: How Much Do Small Reasoning Models Overthink, and Can a Churn-Adaptive Stopping Rule Fix It?},
  author       = {Kapoor, Vaibhav},
  year         = {2026},
  howpublished = {\url{https://github.com/TheVaibhavKapoor/enough-llm-overthinking}}
}
```
