"""Chunking strategies.

* fixed      – sliding window of N words with overlap (simple baseline).
* structure  – split on the document's own structure (Markdown headings,
               blank-line paragraphs, one Slack/email message per block), then
               pack blocks up to N words. Every chunk is prefixed with the
               document title and source so it stays meaningful on its own.
"""
from __future__ import annotations

import re

from .types import Chunk, Document

HEADING = re.compile(r"^#{1,6}\s")


def _header(doc: Document) -> str:
    return f"[{doc.source}] {doc.title}\n"


def fixed_chunks(doc: Document, size: int = 200, overlap: int = 40) -> list[Chunk]:
    words = doc.text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for i, start in enumerate(range(0, len(words), step)):
        piece = " ".join(words[start : start + size])
        chunks.append(
            Chunk(f"{doc.doc_id}#{i}", doc.doc_id, doc.source, doc.title, _header(doc) + piece, i)
        )
        if start + size >= len(words):
            break
    return chunks


def _blocks(text: str) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if HEADING.match(line) and current:
            blocks.append("\n".join(current))
            current = [line]
        elif not line.strip():
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return [b for b in blocks if b.strip()]


def structure_chunks(doc: Document, size: int = 200) -> list[Chunk]:
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_words = 0

    def flush() -> None:
        nonlocal buf, buf_words
        if buf:
            i = len(chunks)
            chunks.append(
                Chunk(f"{doc.doc_id}#{i}", doc.doc_id, doc.source, doc.title,
                      _header(doc) + "\n\n".join(buf), i)
            )
        buf, buf_words = [], 0

    for block in _blocks(doc.text):
        n = len(block.split())
        if n > size:  # one oversized block: fall back to word windows inside it
            flush()
            sub = Document(doc.doc_id, doc.source, doc.title, block)
            for c in fixed_chunks(sub, size=size, overlap=size // 5):
                c.chunk_id = f"{doc.doc_id}#{len(chunks)}"
                c.position = len(chunks)
                chunks.append(c)
            continue
        if buf_words + n > size:
            flush()
        buf.append(block)
        buf_words += n
    flush()
    return chunks


def chunk_document(doc: Document, strategy: str = "structure", size: int = 200) -> list[Chunk]:
    if strategy == "fixed":
        return fixed_chunks(doc, size=size, overlap=size // 5)
    if strategy == "structure":
        return structure_chunks(doc, size=size)
    raise ValueError(f"unknown chunking strategy: {strategy}")
