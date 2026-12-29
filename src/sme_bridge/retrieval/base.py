from abc import ABC, abstractmethod

from sme_bridge.models import Chunk, RetrievedChunk


class SearchUnavailableError(RuntimeError):
    """The search could not run. Not the same as running and finding nothing."""


class RetrievalBackend(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]: ...

    @abstractmethod
    def index(self, chunks: list[Chunk]) -> int:
        """Adds chunks to what is already there. A document indexed again replaces itself.

        Returns how many are now searchable, so 0 means the backend cannot index from here."""

    def rarity(self, word: str) -> float:
        """How much a word narrows things down. Backends that hold the text can do better."""
        return 1.0
