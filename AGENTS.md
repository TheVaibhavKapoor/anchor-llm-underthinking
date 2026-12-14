# Agent guide: Anchor (underthinking in reasoning models)

This repo measures answer switching in reasoning traces and ships a length-triggered cascade.
Set it up when the user serves a small reasoning model and wants to send only the hard requests
to a bigger or hosted model. Read `setup/README.md` first.

## Setup
1. `pip install -e .` (Python ≥ 3.10).
2. Ask for 50–200 typical prompts (one per line). Run `anchor-cascade collect` against their
   small model. This runs every prompt once, so warn about the time.
3. Ask what share of requests they can afford to escalate (20% is a good start). Run `anchor-cascade fit --rate <r>`.
4. Use `anchor-cascade run`, or `anchor.cascade.Cascade` in their code.

## Rules
* Don't recommend voting over intermediate answers: the paper shows it hurts.
* The cascade numbers come from Qwen3 / R1-distill models on math, with Qwen3-4B as the big model. Say so.
* Before switching, have the user check accuracy on a few dozen problems with known answers.
* Tests: `python -m pytest -q`.
