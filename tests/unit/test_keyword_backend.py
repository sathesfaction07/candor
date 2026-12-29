from sme_bridge.models import Chunk
from sme_bridge.retrieval import get_retrieval_backend
from sme_bridge.retrieval.keyword import KeywordBackend


def test_keyword_backend_finds_relevant_chunk(sample_chunks):
    backend = get_retrieval_backend("keyword")
    backend.index(sample_chunks)

    results = backend.search("button battery safety", top_k=2)

    assert len(results) > 0
    assert "button-cell" in results[0].chunk.text.lower()
    assert results[0].score > 0


def test_keyword_backend_finds_the_relevant_chunk(sample_chunks):
    backend = get_retrieval_backend("keyword")
    backend.index(sample_chunks)
    results = backend.search("strangulation hazard cords", top_k=3)
    assert len(results) == 1
    assert "strangulation" in results[0].chunk.text.lower()


def test_keyword_backend_ranks_sensibly(sample_chunks):
    # A query that genuinely matches several chunks. The previous version used a query
    # matching exactly one, then guarded the ordering assertion behind `if len(results) > 1`
    # -- so the test named "ranks sensibly" never checked an ordering at all.
    backend = get_retrieval_backend("keyword")
    backend.index(sample_chunks)
    results = backend.search("accessible products safety", top_k=3)
    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[-1]


def test_keyword_backend_empty_index():
    backend = get_retrieval_backend("keyword")
    results = backend.search("anything", top_k=5)
    assert results == []


def test_keyword_backend_no_match(sample_chunks):
    backend = get_retrieval_backend("keyword")
    backend.index(sample_chunks)

    results = backend.search("xyzabc123nonexistent", top_k=5)
    assert results == []


def test_keyword_backend_index_returns_count(sample_chunks):
    backend = get_retrieval_backend("keyword")
    count = backend.index(sample_chunks)
    assert count == len(sample_chunks)


def test_keyword_backend_index_empty():
    backend = get_retrieval_backend("keyword")
    count = backend.index([])
    assert count == 0


def _chunk(doc, text):
    return Chunk(chunk_id=f"{doc}-{text[:5]}", doc_id=doc, text=text)


def test_indexing_adds_and_a_document_replaces_only_itself(tmp_path):
    path = str(tmp_path / "index.json")
    backend = KeywordBackend(path)
    backend.index([_chunk("a", "magnets enclosed"), _chunk("b", "battery screws")])
    backend.index([_chunk("a", "magnets sealed")])
    # Opened afresh, as the next command would.
    saved = KeywordBackend(path)
    assert sorted(c.text for c in saved.chunks) == ["battery screws", "magnets sealed"]
    assert saved.search("battery")[0].chunk.doc_id == "b"


def test_singular_finds_plural():
    backend = KeywordBackend()
    backend.index([_chunk("a", "Batteries go in a locked compartment.")])
    assert backend.search("battery")
