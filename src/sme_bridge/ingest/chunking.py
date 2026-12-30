import re
import uuid

from sme_bridge.models import Chunk

CHUNK_SIZE = 500
OVERLAP = 100
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def chunk_text(
    text: str,
    doc_id: str,
    page: int | None,
    section: str | None,
    metadata: dict,
) -> list[Chunk]:
    """Pieces short enough to search. One that starts under a heading doesn't run past it, so two
    rules never end up in one piece, and every piece keeps its headings: often only they say what
    a rule is about."""
    chunks = []
    for headings, body in _sections(text):
        chunks += _pieces(body, headings, doc_id, page, section, metadata)
    return chunks


def _sections(text: str) -> list[tuple[list[str], str]]:
    found: list[tuple[list[str], str]] = []
    trail: list[tuple[int, str]] = []
    lines: list[str] = []
    for line in [*text.splitlines(), "# end"]:
        heading = _HEADING.match(line)
        if not heading:
            lines.append(line)
            continue
        if any(x.strip() for x in lines):
            found.append(([name for _, name in trail], "\n".join(lines).strip()))
        level = len(heading[1])
        trail = [(n, name) for n, name in trail if n < level] + [(level, heading[2])]
        lines = []
    return found


def _pieces(
    text: str,
    headings: list[str],
    doc_id: str,
    page: int | None,
    section: str | None,
    metadata: dict,
) -> list[Chunk]:
    # The first heading is the document's title, which every piece shares.
    head = "\n".join(headings[1:] or headings)
    section = section or " > ".join(headings) or None

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        sentence_len = len(sentence)
        if current_length + sentence_len > CHUNK_SIZE and current_chunk:
            chunk_text_str = " ".join(current_chunk)
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=doc_id,
                    text=f"{head}\n{chunk_text_str}" if head else chunk_text_str,
                    page=page,
                    section=section,
                    metadata={**metadata, "head": head} if head else metadata.copy(),
                )
            )
            overlap_text = chunk_text_str[-OVERLAP:] if len(chunk_text_str) > OVERLAP else ""
            current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
            current_length = len(overlap_text) + sentence_len
        else:
            current_chunk.append(sentence)
            current_length += sentence_len

    if current_chunk:
        chunk_text_str = " ".join(current_chunk)
        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                doc_id=doc_id,
                text=f"{head}\n{chunk_text_str}" if head else chunk_text_str,
                page=page,
                section=section,
                metadata={**metadata, "head": head} if head else metadata.copy(),
            )
        )

    return chunks
