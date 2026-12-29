import logging

from sme_bridge.models import Chunk, RetrievedChunk

from .base import RetrievalBackend

logger = logging.getLogger(__name__)


class ChromaDBBackend(RetrievalBackend):
    def __init__(
        self, persist_dir: str = ".chromadb", embedding_model: str = "all-MiniLM-L6-v2", **kwargs
    ):
        import chromadb
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        self.embedding_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self.client = chromadb.PersistentClient(path=persist_dir)
        # Cosine, so that 1 - distance is a similarity. Chroma's default is squared L2.
        self.collection = self.client.get_or_create_collection(
            name="sme_bridge_chunks_cosine",
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_texts=[query], n_results=min(top_k, self.collection.count())
        )
        # Built from what Chroma stored, not from memory, so it works after a restart.
        retrieved = []
        for chunk_id, text, meta, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
            strict=True,
        ):
            chunk = Chunk(
                chunk_id=chunk_id,
                doc_id=meta["doc_id"],
                text=text,
                page=meta.get("page") or None,
                metadata={"source": meta["source"]} if meta.get("source") else {},
            )
            retrieved.append(RetrievedChunk(chunk=chunk, score=max(0.0, 1.0 - distance)))

        return retrieved

    def index(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        self.collection.delete(where={"doc_id": {"$in": sorted({c.doc_id for c in chunks})}})
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {"doc_id": c.doc_id, "page": c.page or 0, "source": c.metadata.get("source", "")}
                for c in chunks
            ],
        )
        logger.info(f"Indexed {len(chunks)} chunks in ChromaDB")
        return len(chunks)
