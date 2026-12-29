"""Does it answer what the documents answer, and refuse what they do not?"""

import json
from pathlib import Path

import pytest

from sme_bridge.config import Settings
from sme_bridge.core.engine import Engine
from sme_bridge.core.gate import ThresholdGate
from sme_bridge.core.ledger import InMemoryLedger
from sme_bridge.ingest import get_reader
from sme_bridge.retrieval.keyword import KeywordBackend

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def engine():
    backend = KeywordBackend()
    for path in sorted((ROOT / "data").glob("*.txt")):
        backend.index(get_reader(path).read(path))
    return Engine(backend, InMemoryLedger(), gate=ThresholdGate(Settings().evidence_gate))


def score(engine, half):
    right = {True: 0, False: 0}
    for item in QUESTIONS[half]:
        answer = engine.answer(item["q"])
        good = answer.answered == item["answerable"]
        if item["answerable"]:
            good = good and item["expect"] in answer.text
        right[item["answerable"]] += good
    return right[True], right[False]


def test_questions_used_to_choose_the_weights(engine):
    assert score(engine, "tuning") == (7, 8)


def test_questions_it_was_not_tuned_on(engine):
    """Out of 8 and 8. Pinned at what was measured, so a change in either direction shows."""
    assert score(engine, "check") == (7, 8)
