from sme_bridge.config import Settings

from .base import RetrievalBackend, SearchUnavailableError
from .bedrock_kb import BedrockKBBackend
from .chromadb_backend import ChromaDBBackend
from .keyword import KeywordBackend

BACKENDS = {
    "keyword": KeywordBackend,
    "chromadb": ChromaDBBackend,
    "bedrock_kb": BedrockKBBackend,
}


def get_retrieval_backend(name: str, **kwargs) -> RetrievalBackend:
    cls = BACKENDS.get(name)
    if not cls:
        available = ", ".join(BACKENDS.keys())
        raise ValueError(f"Unknown retrieval backend: {name}. Available: {available}")
    return cls(**kwargs)


def open_backend(settings: Settings, name: str | None = None) -> RetrievalBackend:
    """The backend the settings describe, with whatever it already holds."""
    return get_retrieval_backend(
        name or settings.retrieval_backend,
        path=settings.index_path,
        knowledge_base_id=settings.bedrock_kb_id,
        region=settings.bedrock_region,
    )


__all__ = [
    "BedrockKBBackend",
    "ChromaDBBackend",
    "KeywordBackend",
    "RetrievalBackend",
    "SearchUnavailableError",
    "get_retrieval_backend",
    "open_backend",
]
