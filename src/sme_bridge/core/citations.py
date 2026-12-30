import logging
import re

from sme_bridge.models import Citation, RetrievedChunk
from sme_bridge.words import content_words, numbers

logger = logging.getLogger(__name__)

# A sentence is supported when one passage holds this share of the words that carry its
# meaning, and every number in it. Counting any three shared words, as this once did, let
# "the", "must" and "be" vouch for a sentence the source never said.
SUPPORT = 0.6


def extract_citations(
    answer_text: str,
    retrieved: list[RetrievedChunk],
) -> tuple[list[Citation], float]:
    sentences = split_sentences(answer_text)
    if not sentences:
        return [], 0.0
    citations = []
    for sentence in sentences:
        for ret in retrieved:
            span = _supporting_span(sentence, ret.chunk.text)
            if span:
                citations.append(cite(ret, span))
                break
    return citations, len(citations) / len(sentences)


def cite(ret: RetrievedChunk, span: str) -> Citation:
    return Citation(
        chunk_id=ret.chunk.chunk_id,
        doc_id=ret.chunk.doc_id,
        page=ret.chunk.page,
        quoted_span=span,
        section=ret.chunk.section,
    )


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n\s*\n", text) if s.strip()]


def _supporting_span(sentence: str, chunk_text: str) -> str | None:
    wanted, figures = content_words(sentence), numbers(sentence)
    if not wanted:
        return None
    best, best_share = None, 0.0
    for window in _sliding_windows(chunk_text, window_size=50):
        share = len(wanted & content_words(window)) / len(wanted)
        if share > best_share and figures <= numbers(window):
            best, best_share = window, share
    return best if best_share >= SUPPORT else None


def _sliding_windows(text: str, window_size: int) -> list[str]:
    words = text.split()
    if len(words) <= window_size:
        return [text]
    return [" ".join(words[i : i + window_size]) for i in range(len(words) - window_size + 1)]
