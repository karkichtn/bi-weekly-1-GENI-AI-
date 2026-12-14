"""Page-by-page PDF ingestion using PyMuPDF with metadata and diagnostics."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageContent:
    """Extracted text and original 1-based page number from the PDF."""

    page_number: int
    text: str
    char_count: int
    word_count: int


@dataclass(frozen=True)
class PDFDocument:
    """Full PDF extraction result along with ingestion statistics."""

    source: str
    path: Path
    file_hash: str
    total_pages: int
    non_empty_pages: int
    empty_pages: list[int] = field(default_factory=list)
    error_pages: dict[int, str] = field(default_factory=dict)
    total_chars: int = 0
    total_words: int = 0
    pages: list[PageContent] = field(default_factory=list)

    def stats(self) -> dict:
        return {
            "source": self.source,
            "path": str(self.path),
            "file_hash": self.file_hash,
            "total_pages": self.total_pages,
            "non_empty_pages": self.non_empty_pages,
            "empty_pages": self.empty_pages,
            "error_pages": self.error_pages,
            "total_chars": self.total_chars,
            "total_words": self.total_words,
        }


def compute_file_sha256(file_path: Path, buffer_size: int = 65536) -> str:
    """Return the SHA-256 hex digest of a file to detect content changes."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(buffer_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_page_text(raw_text: str) -> str:
    """Normalize line endings and excessive blank lines while keeping structure."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def load_pdf(pdf_path: Path | str) -> PDFDocument:
    """Extract text page by page while preserving original 1-based page numbers."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Assigned handbook PDF not found at '{path}'. "
            "Place 'mirai_academic_and_hostel_handbook_50p.pdf' inside the data/ directory."
        )

    file_hash = compute_file_sha256(path)
    pages: list[PageContent] = []
    empty_pages: list[int] = []
    error_pages: dict[int, str] = {}
    total_chars = 0
    total_words = 0

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to open PDF '{path}': {exc}") from exc

    try:
        if doc.needs_pass:
            raise RuntimeError(f"PDF '{path}' is password-protected and cannot be ingested.")

        total_pages = doc.page_count
        if total_pages == 0:
            raise ValueError(f"PDF '{path}' contains zero pages.")

        for index in range(total_pages):
            page_number = index + 1
            try:
                page = doc.load_page(index)
                raw_text = page.get_text("text")
                clean_text = _normalize_page_text(raw_text)
            except Exception as exc:
                error_pages[page_number] = str(exc)
                logger.warning("Error extracting page %d from '%s': %s", page_number, path.name, exc)
                continue

            if not clean_text:
                empty_pages.append(page_number)
                logger.warning("Page %d in '%s' has no extractable text.", page_number, path.name)
                continue

            char_count = len(clean_text)
            word_count = len(clean_text.split())
            total_chars += char_count
            total_words += word_count

            pages.append(
                PageContent(
                    page_number=page_number,
                    text=clean_text,
                    char_count=char_count,
                    word_count=word_count,
                )
            )
    finally:
        doc.close()

    if error_pages:
        logger.warning(
            "PDF '%s' had extraction errors on %d page(s): %s",
            path.name,
            len(error_pages),
            sorted(error_pages.keys()),
        )

    return PDFDocument(
        source=path.name,
        path=path,
        file_hash=file_hash,
        total_pages=total_pages,
        non_empty_pages=len(pages),
        empty_pages=empty_pages,
        error_pages=error_pages,
        total_chars=total_chars,
        total_words=total_words,
        pages=pages,
    )
