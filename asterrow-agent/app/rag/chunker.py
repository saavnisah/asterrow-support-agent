"""Splits documents into retrievable chunks along ## headings.

Chunking by heading (rather than fixed token windows) matters here because the
citation requirement is "filename + relevant heading" - heading-aligned chunks
make that citation exact instead of approximate, and keep each chunk focused on
one policy sub-topic so retrieval precision is higher.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.documents import Document

_HEADING_RE = re.compile(r"^(#{1,2})\s+(.*)$", re.MULTILINE)


@dataclass
class Chunk:
    chunk_id: str
    filename: str
    doc_id: str
    title: str          # document-level title (H1)
    heading: str         # the ## heading this chunk falls under (or title if none)
    text: str
    metadata: dict


def chunk_document(doc: Document) -> list[Chunk]:
    body = doc.body
    headings = list(_HEADING_RE.finditer(body))

    title = doc.metadata.get("title", doc.filename)

    if not headings:
        return [
            Chunk(
                chunk_id=f"{doc.filename}::0",
                filename=doc.filename,
                doc_id=doc.doc_id,
                title=title,
                heading=title,
                text=body.strip(),
                metadata=doc.metadata,
            )
        ]

    chunks = []
    for i, h in enumerate(headings):
        level, heading_text = h.groups()
        start = h.end()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        section_text = body[start:end].strip()

        # Skip the H1 title section itself if it has no body content of its own
        if level == "#" and not section_text:
            continue

        if not section_text:
            continue

        chunks.append(
            Chunk(
                chunk_id=f"{doc.filename}::{i}",
                filename=doc.filename,
                doc_id=doc.doc_id,
                title=title,
                heading=heading_text.strip(),
                text=f"{heading_text.strip()}\n{section_text}",
                metadata=doc.metadata,
            )
        )
    return chunks


def chunk_all(docs: list[Document]) -> list[Chunk]:
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc))
    return all_chunks
