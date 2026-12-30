import json
import logging
import threading
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

from sme_bridge.models import KnowledgeGap

logger = logging.getLogger(__name__)


class GapLedger(ABC):
    @abstractmethod
    def record(self, gap: KnowledgeGap) -> None: ...

    @abstractmethod
    def get(self, gap_id: str) -> KnowledgeGap | None: ...

    @abstractmethod
    def list_open(self) -> list[KnowledgeGap]: ...

    @abstractmethod
    def list_all(self) -> list[KnowledgeGap]: ...

    @abstractmethod
    def mark_answered(self, gap_id: str, answer: str, by: str) -> None: ...

    @abstractmethod
    def mark_indexed(self, gap_id: str) -> None: ...

    @abstractmethod
    def ask_again(self, gap_id: str) -> None:
        """Someone else has the same question."""

    @abstractmethod
    def withdraw(self, gap_id: str) -> bool:
        """Someone who asked has found the answer. The question stays open while others wait.

        False if there is no such open question."""

    @abstractmethod
    def statistics(self) -> dict: ...


class InMemoryLedger(GapLedger):
    def __init__(self):
        self.gaps: dict[str, KnowledgeGap] = {}

    def record(self, gap: KnowledgeGap) -> None:
        self.gaps[gap.gap_id] = gap

    def get(self, gap_id: str) -> KnowledgeGap | None:
        return self.gaps.get(gap_id)

    def list_open(self) -> list[KnowledgeGap]:
        return [g for g in self.gaps.values() if g.status == "open"]

    def list_all(self) -> list[KnowledgeGap]:
        return list(self.gaps.values())

    def mark_answered(self, gap_id: str, answer: str, by: str) -> None:
        gap = self.gaps.get(gap_id)
        if gap:
            gap.sme_answer = answer
            gap.answered_at = datetime.now()
            gap.answered_by = by
            gap.status = "answered"

    def mark_indexed(self, gap_id: str) -> None:
        gap = self.gaps.get(gap_id)
        if gap:
            gap.indexed_at = datetime.now()
            gap.status = "indexed"

    def ask_again(self, gap_id: str) -> None:
        gap = self.gaps.get(gap_id)
        if gap:
            gap.asked += 1

    def withdraw(self, gap_id: str) -> bool:
        gap = self.gaps.get(gap_id)
        if not gap or gap.status != "open":
            return False
        gap.asked -= 1
        if gap.asked < 1:
            gap.status = "withdrawn"
        return True

    def statistics(self) -> dict:
        all_gaps = list(self.gaps.values())
        open_count = sum(1 for g in all_gaps if g.status == "open")
        answered = [g for g in all_gaps if g.answered_at]
        if answered:
            durations = [(g.answered_at - g.asked_at).total_seconds() for g in answered]
            mean_time = sum(durations) / len(durations)
        else:
            mean_time = 0.0
        resolution_rate = len(answered) / len(all_gaps) if all_gaps else 0.0
        return {
            "total": len(all_gaps),
            "open": open_count,
            "mean_time_to_answer_seconds": mean_time,
            "resolution_rate": resolution_rate,
        }


class JSONLLedger(GapLedger):
    def __init__(self, path: str):
        self.path = Path(path)
        self.lock = threading.Lock()
        self._cache: dict[str, KnowledgeGap] = {}
        self._read_to = 0
        self._load()

    def _load(self) -> None:
        """Reads what was added since the last look, by this program or by another one."""
        if not self.path.exists():
            return
        with self.path.open("rb") as f:
            f.seek(self._read_to)
            for line in f:
                if not line.endswith(b"\n"):
                    break  # another program is still writing it
                self._read_to += len(line)
                if line.strip():
                    gap = KnowledgeGap(**json.loads(line))
                    self._cache[gap.gap_id] = gap

    def _append(self, gap: KnowledgeGap) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(gap.model_dump(mode="json")) + "\n")
            self._cache[gap.gap_id] = gap

    def record(self, gap: KnowledgeGap) -> None:
        self._append(gap)

    def get(self, gap_id: str) -> KnowledgeGap | None:
        with self.lock:
            self._load()
        return self._cache.get(gap_id)

    def list_open(self) -> list[KnowledgeGap]:
        with self.lock:
            self._load()
        return [g for g in self._cache.values() if g.status == "open"]

    def list_all(self) -> list[KnowledgeGap]:
        return list(self._cache.values())

    def mark_answered(self, gap_id: str, answer: str, by: str) -> None:
        gap = self.get(gap_id)
        if gap:
            gap.sme_answer = answer
            gap.answered_at = datetime.now()
            gap.answered_by = by
            gap.status = "answered"
            self._append(gap)

    def mark_indexed(self, gap_id: str) -> None:
        gap = self.get(gap_id)
        if gap:
            gap.indexed_at = datetime.now()
            gap.status = "indexed"
            self._append(gap)

    def ask_again(self, gap_id: str) -> None:
        gap = self.get(gap_id)
        if gap:
            gap.asked += 1
            self._append(gap)

    def withdraw(self, gap_id: str) -> bool:
        gap = self.get(gap_id)
        if not gap or gap.status != "open":
            return False
        gap.asked -= 1
        if gap.asked < 1:
            gap.status = "withdrawn"
        self._append(gap)
        return True

    def statistics(self) -> dict:
        all_gaps = list(self._cache.values())
        open_count = sum(1 for g in all_gaps if g.status == "open")
        answered = [g for g in all_gaps if g.answered_at]
        if answered:
            durations = [(g.answered_at - g.asked_at).total_seconds() for g in answered]
            mean_time = sum(durations) / len(durations)
        else:
            mean_time = 0.0
        resolution_rate = len(answered) / len(all_gaps) if all_gaps else 0.0
        return {
            "total": len(all_gaps),
            "open": open_count,
            "mean_time_to_answer_seconds": mean_time,
            "resolution_rate": resolution_rate,
        }


LEDGERS = {
    "memory": InMemoryLedger,
    "jsonl": JSONLLedger,
}


def get_ledger(name: str, **kwargs) -> GapLedger:
    cls = LEDGERS.get(name)
    if not cls:
        available = ", ".join(LEDGERS.keys())
        raise ValueError(f"Unknown ledger backend: {name}. Available: {available}")
    return cls(**kwargs)


__all__ = [
    "GapLedger",
    "InMemoryLedger",
    "JSONLLedger",
    "get_ledger",
]
