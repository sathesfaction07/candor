"""The answering models, with Amazon's side replaced by a stand-in. Nothing here is paid for."""

from unittest.mock import patch

from sme_bridge.assemble import build_engine
from sme_bridge.config import Settings
from sme_bridge.core.prompts import NOT_IN_DOCUMENTS
from sme_bridge.models import Chunk

RULE = "Battery compartments must be secured with a screw."


def ask(monkeypatch, reply):
    monkeypatch.setenv("SB_ENSEMBLE", "true")
    with patch("boto3.client") as client:
        client.return_value.converse.return_value = {
            "output": {"message": {"content": [{"text": reply}]}}
        }
        engine = build_engine(Settings())
        engine.retrieval.index([Chunk(chunk_id="1", doc_id="rules.txt", text=RULE)])
        answer = engine.answer("How must battery compartments be secured?")
        assert client.return_value.converse.call_count == 2
    return answer


def test_both_models_are_asked_and_their_answer_is_checked(monkeypatch):
    answer = ask(monkeypatch, RULE)
    assert answer.answered
    assert answer.confidence.citation_coverage == 1.0
    assert answer.confidence.ensemble_agreement > 0.99


def test_two_models_agreeing_there_is_no_answer_is_not_an_answer(monkeypatch):
    assert not ask(monkeypatch, NOT_IN_DOCUMENTS).answered


def test_no_model_is_used_unless_asked_for():
    assert build_engine(Settings()).ensemble is None
