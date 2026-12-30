import logging

import boto3

from sme_bridge.models import Chunk, RetrievedChunk

from .base import RetrievalBackend, SearchUnavailableError

logger = logging.getLogger(__name__)


class BedrockKBBackend(RetrievalBackend):
    def __init__(self, knowledge_base_id: str = "", region: str = "us-east-1", **kwargs):
        self.kb_id = knowledge_base_id
        self.client = boto3.client("bedrock-agent-runtime", region_name=region)

    def search(self, query: str, top_k: int = 5, region: str | None = None) -> list[RetrievedChunk]:
        # An outage must not look like "nothing found": that would be filed as a gap in the
        # documents, and an expert would be asked something the documents already answer.
        if not self.kb_id:
            raise SearchUnavailableError("No knowledge base ID configured (SB_BEDROCK_KB_ID)")

        how: dict = {"numberOfResults": top_k}
        if region:  # every document needs a "region" in its metadata then
            how["filter"] = {"equals": {"key": "region", "value": region}}
        try:
            response = self.client.retrieve(
                knowledgeBaseId=self.kb_id,
                retrievalQuery={"text": query},
                retrievalConfiguration={"vectorSearchConfiguration": how},
            )
        except Exception as e:
            raise SearchUnavailableError(f"Bedrock KB retrieval failed: {e}") from e

        results = []
        for n, result in enumerate(response.get("retrievalResults", [])):
            text = result.get("content", {}).get("text", "")
            if not text:
                continue
            meta = result.get("metadata", {})
            uri = result.get("location", {}).get("s3Location", {}).get("uri", "")
            page = meta.get("x-amz-bedrock-kb-document-page-number")
            chunk = Chunk(
                chunk_id=str(meta.get("chunk_id") or meta.get("x-amz-bedrock-kb-chunk-id") or n),
                doc_id=str(meta.get("doc_id") or uri.rsplit("/", 1)[-1] or "knowledge base"),
                text=text,
                page=int(page) if page is not None else None,
            )
            results.append(RetrievedChunk(chunk=chunk, score=result.get("score", 0.0)))

        return results

    def index(self, chunks: list[Chunk]) -> int:
        logger.warning(
            "Bedrock KB is filled by syncing its S3 source, not from here, so nothing was indexed"
        )
        return 0
