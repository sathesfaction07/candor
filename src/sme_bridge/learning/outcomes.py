"""Answers that were given, and what people said about them.

Every recorded gap is a refusal, so gaps alone can never teach the gate what a good answer
looks like. This is the other half.
"""

import json
import threading
from pathlib import Path

from pydantic import BaseModel

from sme_bridge.models import ConfidenceBreakdown


class Outcome(BaseModel):
    answer_id: str
    query: str
    text: str
    confidence: ConfidenceBreakdown
    region: str | None = None
    correct: bool | None = None
    judged_by: str | None = None


class OutcomeLog:
    def __init__(self, path: str | None = None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._outcomes: dict[str, Outcome] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    outcome = Outcome(**json.loads(line))
                    self._outcomes[outcome.answer_id] = outcome

    def record(self, outcome: Outcome) -> None:
        with self._lock:
            self._outcomes[outcome.answer_id] = outcome
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(outcome.model_dump(mode="json")) + "\n")

    def judge(self, answer_id: str, correct: bool, by: str = "user") -> Outcome | None:
        outcome = self._outcomes.get(answer_id)
        if outcome is None:
            return None
        judged = outcome.model_copy(update={"correct": correct, "judged_by": by})
        self.record(judged)
        return judged

    def get(self, answer_id: str) -> Outcome | None:
        return self._outcomes.get(answer_id)

    def judged(self) -> list[Outcome]:
        return [o for o in self._outcomes.values() if o.correct is not None]
