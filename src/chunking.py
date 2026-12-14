"""Sentence- and paragraph-aware overlapping text chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.pdf_loader import PageContent

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"\u201c])")


@dataclass(frozen=True)
class TextChunk:
    """A single chunk ready for embedding and vector-store insertion."""

    chunk_id: str
    text: str
    page_number: int
    source: str

    def to_metadata(self) -> dict[str, str | int]:
        return {
            "page_number": self.page_number,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "page_label": f"Page {self.page_number}",
        }


@dataclass(frozen=True)
class _TextUnit:
    text: str
    separator_before: str


def _split_oversized_text(text: str, max_len: int) -> list[str]:
    """Split a single long sentence/line on word boundaries (hard-slice only if needed)."""
    words = text.split()
    if not words:
        return []

    pieces: list[str] = []
    current = ""

    for word in words:
        if len(word) > max_len:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(word), max_len):
                pieces.append(word[start : start + max_len])
            continue

        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_len:
            current = candidate
        else:
            pieces.append(current)
            current = word

    if current:
        pieces.append(current)
    return pieces


def _split_page_into_units(page_text: str, chunk_size: int) -> list[_TextUnit]:
    """Break page text into paragraph/line/sentence units no larger than chunk_size."""
    units: list[_TextUnit] = []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", page_text) if p.strip()]

    for p_idx, paragraph in enumerate(paragraphs):
        para_sep = "\n\n" if p_idx > 0 else ""
        if len(paragraph) <= chunk_size:
            units.append(_TextUnit(text=paragraph, separator_before=para_sep))
            continue

        lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
        for l_idx, line in enumerate(lines):
            line_sep = para_sep if l_idx == 0 else "\n"
            if len(line) <= chunk_size:
                units.append(_TextUnit(text=line, separator_before=line_sep))
                continue

            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(line) if s.strip()]
            for s_idx, sentence in enumerate(sentences):
                sent_sep = line_sep if s_idx == 0 else " "
                if len(sentence) <= chunk_size:
                    units.append(_TextUnit(text=sentence, separator_before=sent_sep))
                else:
                    sub_parts = _split_oversized_text(sentence, chunk_size)
                    for sp_idx, part in enumerate(sub_parts):
                        part_sep = sent_sep if sp_idx == 0 else " "
                        units.append(_TextUnit(text=part, separator_before=part_sep))

    return units


def _join_units(units: list[_TextUnit]) -> str:
    if not units:
        return ""
    parts = [units[0].text]
    for unit in units[1:]:
        parts.append(unit.separator_before or " ")
        parts.append(unit.text)
    return "".join(parts).strip()


def chunk_page(
    page: PageContent,
    source: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[TextChunk]:
    """Split a single PDF page into overlapping chunks without losing its page number."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if not (0 <= chunk_overlap < chunk_size):
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = page.text.strip()
    if not cleaned:
        return []

    units = _split_page_into_units(cleaned, chunk_size)
    if not units:
        return []

    chunks: list[TextChunk] = []
    start = 0
    chunk_num = 1
    total_units = len(units)

    while start < total_units:
        end = start + 1
        current_len = len(units[start].text)

        while end < total_units:
            sep = units[end].separator_before or " "
            added_len = len(sep) + len(units[end].text)
            if current_len + added_len > chunk_size:
                break
            current_len += added_len
            end += 1

        chunk_text = _join_units(units[start:end])
        if chunk_text:
            chunk_id = f"chunk_{page.page_number:02d}_{chunk_num:02d}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    page_number=page.page_number,
                    source=source,
                )
            )
            chunk_num += 1

        if end >= total_units:
            break

        if chunk_overlap == 0:
            start = end
            continue

        # Carry trailing whole units up to chunk_overlap characters while guaranteeing forward progress.
        overlap_len = 0
        next_start = end
        for candidate in range(end - 1, start, -1):
            unit_len = len(units[candidate].text)
            sep_len = len(units[candidate + 1].separator_before or " ") if candidate < end - 1 else 0
            if overlap_len + unit_len + sep_len > chunk_overlap:
                break
            overlap_len += unit_len + sep_len
            next_start = candidate

        start = next_start if next_start > start else end

    return chunks


def chunk_pages(
    pages: list[PageContent],
    source: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[TextChunk]:
    """Chunk all extracted PDF pages independently to preserve exact page attribution."""
    all_chunks: list[TextChunk] = []
    for page in pages:
        all_chunks.extend(
            chunk_page(
                page=page,
                source=source,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks
