import logging
from pathlib import Path

import pymupdf

from sme_bridge.models import Chunk

from .base import DocumentReader
from .chunking import chunk_text

logger = logging.getLogger(__name__)


class PDFReader(DocumentReader):
    def read(self, path: Path) -> list[Chunk]:
        with pymupdf.open(path) as doc:
            pages = [page.get_text() for page in doc]

        chunks = []
        for number, text in enumerate(pages, 1):
            chunks += chunk_text(text, doc_id=path.name, page=number, section=None, metadata={})

        if pages and not chunks:
            logger.warning(f"{path.name} has no text in it. If it is a scan, it needs OCR first")
        logger.info(f"Extracted {len(chunks)} chunks from {len(pages)} pages in {path.name}")
        return chunks
