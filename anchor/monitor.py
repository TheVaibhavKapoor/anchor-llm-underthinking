"""Online answer-trajectory monitor.

Feed it the model's probed answer every ~128 thinking tokens. It tracks how
often the answer changes and how long the trace is: the two label-free warning
signs studied in the paper. Our results say: keep the model's *final* answer
(do not vote over the trajectory), and treat a long, high-churn trace as a
likely error.

    mon = TrajectoryMonitor()
    for chunk in thinking:                       # every ~128 tokens
        mon.update(probe_answer(text), n_tokens)
    mon.final_answer, mon.switches, mon.length
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


def _norm(a: str) -> str:
    return a.strip().replace(" ", "").rstrip(".").lower()


@dataclass
class TrajectoryMonitor:
    same: Callable[[str, str], bool] = lambda a, b: _norm(a) == _norm(b)
    answers: list[str] = field(default_factory=list)   # non-empty probed answers, in order
    tokens: list[int] = field(default_factory=list)    # thinking tokens at each of those probes
    switches: int = 0
    length: int = 0

    def update(self, answer: str | None, n_tokens: int) -> None:
        """Record one probe. Empty probes only advance the token count."""
        self.length = n_tokens
        if answer is None or not answer.strip():
            return
        if self.answers and not self.same(self.answers[-1], answer):
            self.switches += 1
        self.answers.append(answer)
        self.tokens.append(n_tokens)

    @property
    def final_answer(self) -> str | None:
        return self.answers[-1] if self.answers else None

    @property
    def distinct_answers(self) -> int:
        reps: list[str] = []
        for a in self.answers:
            if not any(self.same(a, r) for r in reps):
                reps.append(a)
        return len(reps)

    def risk(self, length_threshold: int, switch_threshold: int | None = None) -> bool:
        """True if the trace looks lost. Calibrate thresholds on your own model:
        in the paper, length alone flags errors about as well as length + switches."""
        if self.length >= length_threshold:
            return True
        return switch_threshold is not None and self.switches >= switch_threshold
