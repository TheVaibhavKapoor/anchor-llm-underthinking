# Anchor: explainer video script

Narrated, about 91 seconds, 1920×1080. Order: problem → context → idea → results → takeaway.
Every number on screen and in the voiceover comes from `results/results.json` or the public trace files. The A/B diagram in the idea scene is an illustration and is labelled as one.
Voice: [Kokoro-82M](https://github.com/hexgrad/kokoro) (Apache-2.0), voice "am_michael", run offline with kokoro-onnx. Music: synthesized, A minor, 120 BPM, ducked under the voice.

## 1. Problem
**On screen:** a real trace, Qwen3-1.7B on MATH-500 #293 (level 5), sample 1. Its answers: [−2, 2) → [−8/3, 2) → (−∞, 8/3] → **(3/5, 8/3] ✓** (from token 624) → (3/5, 8/3) ✗ (from token 1,664, until the end at 3,428).

> Reasoning models change their minds as they think. On hard problems, that can cost them the answer.
> This model found the right answer at token six hundred and twenty-four, and held it for over nine hundred tokens.
> Then it changed one bracket, and got it wrong.

## 2. Context
**On screen:** "Underthinking", with Wang et al.'s 418% figure. Then mean answer switches on hard problems, correct vs wrong, for each model: 5.3/11.3, 6.3/14.3, 6.1/14.5, 6.2/16.2.

> Researchers call this underthinking. Wrong answers come with far more switching.
> We checked eight thousand, four hundred and eighty traces from four small open models. Same pattern.
> On hard problems, wrong traces switch answers more than twice as often.

## 3. Idea
**On screen:** the Anchor logo and "hypotheses written down before the analysis". Then an illustration: answer A held 1,000 tokens, B held 300 at the end; the final answer is B, the Anchor vote is A.

> So we tested a simple fix, and wrote down our hypotheses before looking. We call it Anchor.
> Every answer the model held gets a vote, weighted by how long it held it.
> A late, wrong switch can no longer override a good earlier answer.

## 4. Results
**On screen:** "It failed." with time-weighted vote minus final answer on hard problems (−9.5, −6.7, −11.6, −8.8 points, with 95% CIs). Then a real trace, Qwen3-1.7B on MATH-500 #125: 10 → 12 → 13−16=−3 → **3** (held 1,654 tokens) → −3 ✓ at token 2,294. Then "12–43×".

> It failed. On hard problems, voting was seven to twelve points worse than the final answer, on every model.
> Here's why. This model said three, for sixteen hundred tokens. Then, at the very end, it fixed it to minus three. The vote picks three.
> Small models fix a wrong answer twelve to forty-three times as often as they drop a right one.

## 5. Takeaway and outro
**On screen:** "Keep the final answer." / "Thinking length works best (AUC 0.84–0.88)". Then the logo and the repository URL.

> So keep the final answer. And if you need a warning sign, thinking length works best.
> Anchor. A pre-registered negative result. Paper, code and Colab are open source.

Note: in the opening trace (#293) the wrong final answer was also held longer than the right one, so a time-weighted vote would not have rescued it either. That is consistent with the results; the video does not claim otherwise.
