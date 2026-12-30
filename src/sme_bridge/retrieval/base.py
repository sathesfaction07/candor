from abc import ABC, abstractmethod

from sme_bridge.models import Chunk, RetrievedChunk


class SearchUnavailableError(RuntimeError):
    """The search could not run. Not the same as running and finding nothing."""


class RetrievalBackend(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int = 5, region: str | None = None) -> list[RetrievedChunk]:
        """The best passages. With a region: its own, and those that count everywhere.

        Without one: only those that count everywhere, never the rules of some region."""

    def regions(self) -> list[str]:
        """The regions there are documents for, as far as this backend knows."""
        return []

    @abstractmethod
    def index(self, chunks: list[Chunk]) -> int:
        """Adds chunks to what is already there. A document indexed again replaces itself.

        Returns how many are now searchable, so 0 means the backend cannot index from here."""

    def rarity(self, word: str) -> float:
        """How much a word narrows things down. Backends that hold the text can do better."""
        return 1.0
