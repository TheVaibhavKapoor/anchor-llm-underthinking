# Anchor setup: escalate when a small reasoning model thinks too long

The paper rejected its own fix: voting over one trace's intermediate answers loses 4–12 points.
It did find a cheap, reliable warning sign: **long thinking means a likely wrong answer**
(AUC 0.84–0.88, better than answer churn or the model's confidence). `anchor-cascade` uses
that sign to route each request:

1. The small model answers, with its output capped at a length threshold.
2. If it finishes under the cap, its answer is used.
3. If it hits the cap, it is stopped and the request goes to the big model.

The threshold is fitted **without labels**: run the small model on 50–200 of your typical
prompts, then choose the escalation rate you can afford.

```bash
pip install "anchor-llm-underthinking @ git+https://github.com/TheVaibhavKapoor/anchor-llm-underthinking"
anchor-cascade collect prompts.txt --small Qwen/Qwen3-1.7B --small-url http://localhost:8000/v1
anchor-cascade fit lengths.jsonl --rate 0.2           # writes cascade.json
anchor-cascade run "question" --small Qwen/Qwen3-1.7B --small-url http://localhost:8000/v1 \
                              --big Qwen/Qwen3-4B --big-url http://localhost:8001/v1
```

It works with any OpenAI-compatible chat API: vLLM, SGLang, llama.cpp, Ollama, or hosted models.
In Python: `Cascade(Endpoint(...), Endpoint(...), threshold)(prompt)`.
For a live flag without a second model, use `anchor.monitor.TrajectoryMonitor.risk()`.

## What it did on the public traces (exploratory, escalating 20%)

The threshold was chosen on 4 of 5 problem folds and tested on the fifth. Comparisons
escalate the same share of problems by low confidence or at random.
"Break-even" is the price ratio (big-model token ÷ small-model token) above which the
cascade costs less than always using the big model.

| Small → big | Accuracy small / big | Cascade (length) | Low confidence | Random | Length − random, points [95% CI] | Share of big model's gain | Big-model tokens saved | Break-even |
|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b → qwen3-4b | 71.7 / 92.0 | 82.0 | 80.0 | 76.2 | +5.8 [4.2, 7.3] | 51% | 59% | 1.44× |
| qwen3-1.7b → qwen3-4b | 86.4 / 92.0 | 90.9 | 89.4 | 87.8 | +3.1 [2.2, 4.1] | 81% | 56% | 1.56× |
| r1-distill-1.5b → qwen3-4b | 82.1 / 92.0 | 89.6 | 86.9 | 84.3 | +5.3 [4.2, 6.6] | 76% | 60% | 1.33× |

The small models think about as long as Qwen3-4B (about 3,000 tokens), so the cascade does
**not** save total tokens. It saves when big-model tokens cost more: a larger model, a hosted
flagship, or a busy GPU. All results are in `results/exploratory_cascade.json`.

## What is measured and what is not

| Part | Evidence |
|---|---|
| Voting over intermediate answers hurts | Pre-registered H2/H3: rejected on all four models. Not used. |
| Thinking length flags wrong answers | Exploratory in the paper: AUC 0.84–0.88. |
| Escalating by length beats random and low-confidence escalation | Exploratory (`scripts/exploratory_cascade.py`): the table above, with Qwen3-4B as the only big model, on GSM8K, MATH-500 and AIME. |
| Label-free threshold from your own prompts | Engineering. It only sets the escalation rate; check accuracy on a few dozen problems with known answers. |
| Hosted models, non-math tasks, other model pairs | Not measured. |
