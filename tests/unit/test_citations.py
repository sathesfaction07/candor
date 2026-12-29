from sme_bridge.core.citations import extract_citations
from sme_bridge.models import Chunk, RetrievedChunk

SUPPORTED = (
    "Button-cell batteries must be secured. Products with accessible batteries are prohibited."
)


def test_zero_support(retrieved_chunks):
    answer = "This answer discusses completely unrelated topics like quantum physics."
    citations, coverage = extract_citations(answer, retrieved_chunks)
    assert coverage == 0.0
    assert citations == []


def test_full_support(retrieved_chunks):
    citations, coverage = extract_citations(SUPPORTED, retrieved_chunks)
    assert coverage >= 0.5
    assert len(citations) > 0


def test_partial_support(retrieved_chunks):
    answer = "Batteries must be secured. Also, quantum entanglement is fascinating."
    citations, coverage = extract_citations(answer, retrieved_chunks)
    assert 0.0 < coverage < 1.0
    assert len(citations) > 0


def test_empty_answer(retrieved_chunks):
    citations, coverage = extract_citations("", retrieved_chunks)
    assert coverage == 0.0
    assert citations == []


def test_citation_includes_chunk_metadata(retrieved_chunks):
    citations, coverage = extract_citations(SUPPORTED, retrieved_chunks)
    assert coverage > 0.0
    assert citations, "supported text must yield at least one citation"
    assert citations[0].chunk_id == "chunk-001"
    assert citations[0].doc_id == "safety.pdf"


def _source(text):
    return [RetrievedChunk(chunk=Chunk(chunk_id="c", doc_id="d", text=text), score=1.0)]


def test_common_words_do_not_vouch_for_a_sentence():
    source = _source("The battery must be in the box and it must be secured with a screw.")
    assert extract_citations("The refund must be in the post and it must be paid.", source)[1] == 0


def test_a_changed_number_is_not_supported():
    source = _source("Thermal fuses must activate at temperatures above 85 degrees.")
    assert extract_citations("Thermal fuses activate at temperatures above 85.", source)[1] == 1
    assert extract_citations("Thermal fuses activate at temperatures above 95.", source)[1] == 0
