import json
import logging
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sme_bridge.models import Chunk, RetrievedChunk
from sme_bridge.words import content_words, word_list

from .base import RetrievalBackend

logger = logging.getLogger(__name__)


class KeywordBackend(RetrievalBackend):
    def __init__(self, path: str | None = None, **kwargs):
        # With a path, the index is a file, so what one command ingests the next can search.
        self.path = Path(path) if path else None
        self.chunks: list[Chunk] = []
        # The same word matching as the scoring, so "battery" finds "batteries".
        self.vectorizer = TfidfVectorizer(analyzer=word_list)
        self.vectors = None
        self._seen_in: Counter[str] = Counter()
        if self.path and self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.chunks = [Chunk(**c) for c in saved]
            self._rebuild()

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self.chunks or self.vectors is None:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.vectors).flatten()

        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score > 0:
                results.append(RetrievedChunk(chunk=self.chunks[idx], score=score))

        return results

    def index(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        replaced = {c.doc_id for c in chunks}
        self.chunks = [c for c in self.chunks if c.doc_id not in replaced] + list(chunks)
        self._rebuild()
        self._save()
        logger.info(f"Indexed {len(chunks)} chunks")
        return len(chunks)

    def rarity(self, word: str) -> float:
        # A word found nowhere scores highest: it is the likeliest sign of a question these
        # documents do not answer.
        return math.log((len(self.chunks) + 1) / (1 + self._seen_in[word])) + 1

    def _rebuild(self) -> None:
        try:
            self.vectors = self.vectorizer.fit_transform([c.text for c in self.chunks])
        except ValueError:  # nothing but stop words
            self.vectors = None
        self._seen_in = Counter(w for c in self.chunks for w in content_words(c.text))

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Written beside the old file and swapped in, so a crash cannot leave half an index.
        fresh = self.path.with_suffix(self.path.suffix + ".new")
        fresh.write_text(
            json.dumps([c.model_dump(mode="json") for c in self.chunks]), encoding="utf-8"
        )
        os.replace(fresh, self.path)
