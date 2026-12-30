"""Runs only where the [vector] extra is installed. The model that turns text into numbers is
replaced by a simple count of letters, so nothing is downloaded."""

import pytest

from sme_bridge.ingest.chunking import chunk_text

chromadb = pytest.importorskip("chromadb")


class Letters(chromadb.EmbeddingFunction):
    def __init__(self, model_name=""):
        pass

    def __call__(self, input):
        return [[float(t.lower().count(c)) + 0.01 for c in "abcdefghijklmnopqrst"] for t in input]


@pytest.fixture
def backend(tmp_path, monkeypatch):
    from chromadb.utils import embedding_functions

    from sme_bridge.retrieval.chromadb_backend import ChromaDBBackend

    monkeypatch.setattr(embedding_functions, "SentenceTransformerEmbeddingFunction", Letters)
    backend = ChromaDBBackend(persist_dir=str(tmp_path))
    for region, years in (("US", 3), ("DE", 5), (None, 9)):
        text = f"# Rules\n\n## Test reports\n\nLess than {years} years old."
        backend.index(chunk_text(text, "rules.md", None, None, {"region": region}))
    return backend


def test_a_region_sees_its_own_rules_and_those_for_everyone(backend):
    assert backend.regions() == ["DE", "US"]
    texts = {
        region: sorted(r.chunk.text[-12:] for r in backend.search("years old", 5, region))
        for region in ("US", "DE", None)
    }
    assert texts == {
        "US": ["3 years old.", "9 years old."],
        "DE": ["5 years old.", "9 years old."],
        None: ["9 years old."],
    }


def test_headings_come_back_with_the_passage(backend):
    chunk = backend.search("years old", 1, "US")[0].chunk
    assert chunk.section == "Rules > Test reports"
    assert chunk.metadata["head"] == "Test reports"


def test_indexing_a_document_again_replaces_it_in_its_own_region_only(backend):
    backend.index(chunk_text("Less than 4 years old.", "rules.md", None, None, {"region": "US"}))
    assert sorted(r.chunk.text[-12:] for r in backend.search("years old", 5, "US")) == [
        "4 years old.",
        "9 years old.",
    ]
    assert len(backend.search("years old", 5, "DE")) == 2
