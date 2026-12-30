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


def questions(name):
    return json.loads((ROOT / "evals" / name).read_text(encoding="utf-8"))


def engine_with(paths):
    backend = KeywordBackend()
    for path in paths:
        backend.index(get_reader(path).read(path))
    return Engine(backend, InMemoryLedger(), gate=ThresholdGate(Settings().evidence_gate))


@pytest.fixture(scope="module")
def engine():
    return engine_with(sorted((ROOT / "data").glob("*.txt")))


@pytest.fixture(scope="module")
def staff():
    return engine_with([ROOT / "data" / "us" / "case-rules.md"])


def score(engine, half):
    right = {True: 0, False: 0}
    for item in questions("questions.json")[half]:
        answer = engine.answer(item["q"])
        good = answer.answered == item["answerable"]
        if item["answerable"]:
            good = good and item["expect"] in answer.text
        right[item["answerable"]] += good
    return right[True], right[False]


def staff_score(engine, half):
    """(answered from the right rule, answered from a wrong one, refused but showed the right rule,
    refused rightly)"""
    right = wrong = shown = refused = 0
    for item in questions("staff_questions.json")[half]:
        answer = engine.answer(item["q"])
        source = answer.citations[0] if answer.answered else answer.closest
        found = bool(source and item["section"] and source.section.endswith(item["section"]))
        right += answer.answered and found
        wrong += answer.answered and not found
        shown += not answer.answered and found
        refused += not answer.answered and item["section"] is None
    return right, wrong, shown, refused


# Every number below is pinned at what was measured, so a change in either direction shows.


def test_questions_used_to_choose_the_weights(engine):
    assert score(engine, "tuning") == (7, 8)


def test_questions_it_was_not_tuned_on(engine):
    """Out of 8 and 8."""
    assert score(engine, "check") == (7, 8)


def test_staff_questions_used_to_choose_the_gate(staff):
    """12 that a rule answers, 6 that none does."""
    assert staff_score(staff, "tuning") == (6, 0, 4, 6)


def test_staff_questions_it_was_not_tuned_on(staff):
    """16 that a rule answers, 8 that none does."""
    assert staff_score(staff, "check") == (5, 0, 8, 8)
