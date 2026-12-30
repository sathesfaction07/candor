"""What the browser window and the expert's page rely on: regions, follow-ups, the closest
passage, and questions that reach an expert once."""

import json

import pytest

import sme_bridge.app as service
from sme_bridge.core.engine import Engine
from sme_bridge.core.gate import ThresholdGate
from sme_bridge.core.ledger import InMemoryLedger, JSONLLedger
from sme_bridge.ingest.chunking import chunk_text
from sme_bridge.learning.outcomes import OutcomeLog
from sme_bridge.retrieval.keyword import KeywordBackend

US = """# Rules, United States

## Test reports

A test report must be less than 3 years old. It must come from an accredited lab.

Also asked as: paperwork.

## First rejection

Use Template A. Name the document that is missing.

## Third rejection

Use Template C. A team lead approves it.
"""
DE = """# Rules, Germany

## Test reports

A test report must be less than 5 years old.
"""


def documents(path=None, **by_region):
    backend = KeywordBackend(path)
    for region, text in by_region.items():
        backend.index(chunk_text(text, "rules.md", None, None, {"region": region}))
    return backend


@pytest.fixture
def engine():
    return Engine(documents(US=US, DE=DE), InMemoryLedger(), gate=ThresholdGate(0.55))


@pytest.fixture
def client(engine, monkeypatch, tmp_path):
    monkeypatch.setattr(service, "engine", engine)
    monkeypatch.setattr(service, "ledger", engine.ledger)
    monkeypatch.setattr(service, "outcomes", OutcomeLog(str(tmp_path / "outcomes.jsonl")))
    return service.app.test_client()


def ask(client, query, region="US", **more):
    return client.post("/api/query", json={"query": query, "region": region, **more}).get_json()


# Regions


def test_each_region_gets_its_own_rule(engine):
    """Both files are called rules.md, so one used to replace the other."""
    assert "3 years" in engine.answer("How old can a test report be?", region="US").text
    assert "5 years" in engine.answer("How old can a test report be?", region="DE").text


def test_another_regions_rule_is_never_used(engine):
    refused = engine.answer("Which template for a first rejection?", region="DE")
    assert not refused.answered
    assert "Template" not in (refused.closest.quoted_span if refused.closest else "")
    assert not engine.answer("How old can a test report be?").answered, "no region given"


def test_an_experts_answer_counts_for_the_region_it_was_asked_for(engine):
    question = "Which laboratory tests drones?"
    gap = engine.answer(question, region="DE").gap_id
    engine.ingest_sme_answer(gap, "Drones go to the lab in Bremen.")
    assert "Bremen" in engine.answer(question, region="DE").text
    assert not engine.answer(question, region="US").answered


def test_the_service_never_guesses_the_region(client):
    for region in (None, "FR"):
        got = client.post("/api/query", json={"query": "How old?", "region": region})
        assert got.status_code == 400
        assert "DE, US" in got.get_json()["error"]
    assert client.get("/api/regions").get_json() == {"regions": ["DE", "US"]}


# Words and headings


def test_first_and_third_are_not_the_same_question(engine):
    """scikit-learn's list of words to ignore holds both, so either rule was as good."""
    assert "Template A" in engine.answer("Which template for a first rejection?", region="US").text
    assert "Template C" in engine.answer("Which template for a third rejection?", region="US").text


def test_two_rules_never_share_a_piece():
    pieces = chunk_text(US, "rules.md", None, None, {})
    assert [p.section.split(" > ")[-1] for p in pieces] == [
        "Test reports",
        "First rejection",
        "Third rejection",
    ]


def test_other_words_help_to_find_a_rule_but_are_not_quoted(engine):
    answer = engine.answer("How old can the paperwork be?", region="US")
    assert "3 years" in answer.text
    assert "Also asked as" not in answer.text


def test_it_refuses_if_another_passage_is_about_part_of_the_question(engine):
    answer = engine.answer("Does the test report name the accredited lab, Template C?", region="US")
    assert not answer.answered


# Follow-ups


def test_a_follow_up_is_understood_from_the_question_before_it(engine):
    before = "What about a test report?"
    answer = engine.answer("And how old can it be?", region="US", before=before)
    assert answer.answered and answer.follow_up
    assert "3 years" in answer.text


def test_a_follow_up_about_something_new_does_not_repeat_the_last_answer(engine):
    before = "How old can a test report be?"
    answer = engine.answer("And who pays for it?", region="US", before=before)
    assert not answer.answered
    # The expert can't make sense of "who pays for it" alone either.
    assert before in engine.ledger.get(answer.gap_id).query


def test_one_word_of_a_follow_up_does_not_find_another_rule(engine):
    """ "Old" is in the rule about test reports, but the person is asking about Template C."""
    before = "Which template for a third rejection?"
    assert not engine.answer("And how old can it be?", region="US", before=before).answered


def test_a_question_that_stands_alone_is_not_mixed_with_the_one_before(engine):
    answer = engine.answer(
        "Which printer is on the second floor?", region="US", before="How old can a test report be?"
    )
    assert not answer.answered and not answer.follow_up


# Refusals


def test_a_refusal_shows_the_closest_passage_as_what_it_is(client):
    got = ask(client, "Is the accredited lab expensive during holidays in summer?")
    assert got["answered"] is False
    assert "accredited lab" in got["closest"]["quoted_span"]
    assert got["closest"]["section"].endswith("Test reports")
    assert got["citations"] == []


def test_the_expert_gets_the_same_question_once_most_wanted_first(client):
    first = ask(client, "Who repairs the printer?")["gap_id"]
    ask(client, "Who waters the plants?")
    assert ask(client, "who repairs  the printer?")["gap_id"] == first
    gaps = client.get("/api/gaps").get_json()["gaps"]
    assert [(g["query"], g["asked"]) for g in gaps] == [
        ("Who repairs the printer?", 2),
        ("Who waters the plants?", 1),
    ]


def test_a_question_stays_open_while_somebody_still_waits(client):
    gap = ask(client, "Who repairs the printer?")["gap_id"]
    ask(client, "Who repairs the printer?")
    for left in (1, 0):
        assert client.post(f"/api/gaps/{gap}/withdraw").status_code == 200
        assert client.get("/api/gaps").get_json()["count"] == left
    assert client.post(f"/api/gaps/{gap}/withdraw").status_code == 404


def test_finding_it_yourself_teaches_the_system_nothing(client, engine):
    question = "Is the accredited lab expensive during holidays in summer?"
    client.post(f"/api/gaps/{ask(client, question)['gap_id']}/withdraw")
    assert ask(client, question)["answered"] is False


def test_an_answer_that_did_not_help_goes_to_the_expert(client):
    given = ask(client, "How old can a test report be?")
    got = client.post(
        f"/api/answers/{given['answer_id']}/not-helpful", json={"note": "It is for a toy"}
    )
    gap = client.get("/api/gaps").get_json()["gaps"][0]
    assert gap["gap_id"] == got.get_json()["gap_id"]
    assert "3 years" in gap["sme_question"] and "It is for a toy" in gap["sme_question"]
    assert client.post("/api/answers/none/not-helpful", json={}).status_code == 404


def test_the_person_who_asked_can_see_the_experts_answer(client):
    gap = ask(client, "Who repairs the printer?")["gap_id"]
    assert client.get(f"/api/gaps/{gap}").get_json()["answer"] is None
    client.post(f"/api/gaps/{gap}/answer", json={"answer": "Ravi, on the first floor."})
    assert client.get(f"/api/gaps/{gap}").get_json()["answer"] == "Ravi, on the first floor."
    assert ask(client, "Who repairs the printer?")["citations"][0]["from_expert"] is True


# Two programs at once: the service, and the command line


def test_the_service_sees_what_the_command_line_added(tmp_path):
    path = str(tmp_path / "index.json")
    running = documents(path, US=US)
    documents(path, FR="# Rules\n\n## Labels\n\nLabels must be in French.\n")
    assert running.regions() == ["FR", "US"]
    running.index(chunk_text(DE, "rules.md", None, None, {"region": "DE"}))
    assert documents(path).regions() == ["DE", "FR", "US"], "nothing was overwritten"


def test_a_gap_answered_by_another_program_is_not_open_here(tmp_path, engine):
    path = str(tmp_path / "gaps.jsonl")
    engine.ledger = here = JSONLLedger(path)
    gap = engine.answer("Who repairs the printer?", region="US").gap_id
    there = JSONLLedger(path)
    there.mark_answered(gap, "Ravi", "me")
    assert here.list_open() == []
    # A line that is still being written is left for the next look.
    whole = json.dumps(there.get(gap).model_copy(update={"gap_id": "new"}).model_dump(mode="json"))
    with open(path, "a", encoding="utf-8") as f:
        f.write(whole[:50])
        f.flush()
        assert here.get("new") is None
        f.write(whole[50:] + "\n")
    assert here.get("new") is not None


def test_the_experts_page_is_served(client):
    page = client.get("/expert")
    assert page.status_code == 200 and b"Questions for you" in page.data
    assert b"innerHTML" not in page.data, "what people typed is shown as text, never as code"
