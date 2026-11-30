"""Splitting text into chunks.

Decision: split on Markdown headings first, and only then by size. A chunk
spanning two sections ("Paracetamol dosage" + "Ibuprofen contraindications")
retrieves badly, and with medical content mixing sections is dangerous, not
merely imprecise. The heading is kept separately and prepended to the text
before embedding, so the chunk does not lose its context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


@dataclass
class Chunk:
    ordinal: int
    heading: str | None
    text: str

    @property
    def text_to_embed(self) -> str:
        """The heading goes into the embedding; otherwise a chunk reading
        'take every 8 hours' never matches 'paracetamol dosage'."""
        return f"{self.heading}\n\n{self.text}" if self.heading else self.text


def _sections(markdown: str) -> list[tuple[str | None, str]]:
    cuts = [(m.start(), m.group(2).strip()) for m in HEADING.finditer(markdown)]
    if not cuts:
        return [(None, markdown.strip())]

    sections: list[tuple[str | None, str]] = []
    preamble = markdown[: cuts[0][0]].strip()
    if preamble:
        sections.append((None, preamble))

    for i, (pos, title) in enumerate(cuts):
        end = cuts[i + 1][0] if i + 1 < len(cuts) else len(markdown)
        body = markdown[pos:end]
        body = HEADING.sub("", body, count=1).strip()
        if body:
            sections.append((title, body))
    return sections


def _split_by_size(text: str, maximum: int, overlap: int) -> list[str]:
    """Cuts on a paragraph boundary, and if a single paragraph already exceeds
    the maximum, on a sentence boundary. Never mid-word."""
    if len(text) <= maximum:
        return [text]

    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= maximum:
            units.append(paragraph)
        else:
            units.extend(
                s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph) if s.strip()
            )

    pieces: list[str] = []
    current = ""
    for u in units:
        candidate = f"{current}\n\n{u}" if current else u
        if len(candidate) <= maximum or not current:
            current = candidate
        else:
            pieces.append(current)
            # Overlap: carry the tail of the previous chunk so an idea cut right
            # at the boundary is not lost on both sides.
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n\n{u}".strip() if tail else u
    if current:
        pieces.append(current)
    return pieces


def split(markdown: str, maximum: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in _sections(markdown):
        for piece in _split_by_size(body, maximum, overlap):
            chunks.append(Chunk(ordinal=len(chunks), heading=heading, text=piece))
    return chunks
