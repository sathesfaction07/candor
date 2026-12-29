from unittest.mock import MagicMock, patch

import pytest

from sme_bridge.config import Settings
from sme_bridge.retrieval import SearchUnavailableError, get_retrieval_backend, open_backend


@patch("boto3.client")
def test_a_missing_knowledge_base_is_an_error_not_an_empty_result(mock_boto_client):
    backend = get_retrieval_backend("bedrock_kb", knowledge_base_id="", region="us-east-1")
    with pytest.raises(SearchUnavailableError, match="SB_BEDROCK_KB_ID"):
        backend.search("test query", top_k=5)
    mock_boto_client.return_value.retrieve.assert_not_called()


@patch("boto3.client")
def test_the_configured_knowledge_base_reaches_the_backend(mock_boto_client, monkeypatch):
    monkeypatch.setenv("SB_BEDROCK_KB_ID", "kb-9")
    assert open_backend(Settings(), "bedrock_kb").kb_id == "kb-9"


@patch("boto3.client")
def test_bedrock_kb_search_with_results(mock_boto_client, sample_chunks):
    mock_client = MagicMock()
    mock_boto_client.return_value = mock_client

    mock_client.retrieve.return_value = {
        "retrievalResults": [
            {
                "content": {"text": sample_chunks[0].text},
                "metadata": {"x-amz-bedrock-kb-document-page-number": 4.0},
                "location": {"s3Location": {"uri": "s3://bucket/sops/safety.pdf"}},
                "score": 0.95,
            }
        ]
    }

    backend = get_retrieval_backend("bedrock_kb", knowledge_base_id="kb-123", region="us-east-1")
    results = backend.search("battery safety", top_k=3)

    assert len(results) == 1
    # Straight from the reply, with nothing indexed in this process first.
    assert results[0].chunk.text == sample_chunks[0].text
    assert (results[0].chunk.doc_id, results[0].chunk.page) == ("safety.pdf", 4)
    assert results[0].score == 0.95


@patch("boto3.client")
def test_an_outage_is_not_mistaken_for_finding_nothing(mock_boto_client):
    mock_boto_client.return_value.retrieve.side_effect = Exception("API Error")
    backend = get_retrieval_backend("bedrock_kb", knowledge_base_id="kb-123", region="us-east-1")
    with pytest.raises(SearchUnavailableError, match="API Error"):
        backend.search("test", top_k=5)


@patch("boto3.client")
def test_it_says_it_cannot_index(mock_boto_client, sample_chunks):
    backend = get_retrieval_backend("bedrock_kb", knowledge_base_id="kb-123", region="us-east-1")
    assert backend.index(sample_chunks) == 0
