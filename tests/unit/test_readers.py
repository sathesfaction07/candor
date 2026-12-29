from pathlib import Path

import pymupdf
import pytest

from sme_bridge.ingest import get_reader


def test_get_reader_unknown_extension():
    fake_path = Path("document.xyz")

    with pytest.raises(ValueError) as exc_info:
        get_reader(fake_path)

    error_msg = str(exc_info.value)
    assert "Unsupported file type" in error_msg
    assert ".xyz" in error_msg
    assert ".pdf" in error_msg
    assert ".txt" in error_msg
    assert ".md" in error_msg


def test_get_reader_supported_extensions():
    for ext in [".pdf", ".txt", ".md"]:
        fake_path = Path(f"document{ext}")
        reader = get_reader(fake_path)
        assert reader is not None


def test_a_real_pdf_is_read_page_by_page(tmp_path):
    path = tmp_path / "rules.pdf"
    with pymupdf.open() as doc:
        for line in ("Battery compartments must be secured.", "Magnets must be enclosed."):
            doc.new_page().insert_text((72, 72), line)
        doc.save(path)
    chunks = get_reader(path).read(path)
    assert [(c.page, c.text.strip()) for c in chunks] == [
        (1, "Battery compartments must be secured."),
        (2, "Magnets must be enclosed."),
    ]
