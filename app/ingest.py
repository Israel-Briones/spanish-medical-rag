"""Ingestion: markdown -> chunks -> embeddings -> pgvector."""
from __future__ import annotations

import logging

from .chunking import split
from .config import settings
from .db import connection
from .embeddings import get_embedder

log = logging.getLogger(__name__)


def ingest(title: str, source: str, markdown: str) -> dict:
    """Idempotent per `source`: re-ingesting the same document replaces its chunks.

    Without this, running ingestion twice duplicates all the content and the
    top-k fills up with copies of the same chunk.
    """
    chunks = split(markdown, settings.chunk_chars, settings.chunk_overlap)
    if not chunks:
        return {"document_id": None, "chunks": 0}

    emb = get_embedder()
    vectors = emb.embed_documents([c.text_to_embed for c in chunks])

    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rag.documents (title, source) VALUES (%s, %s)
                ON CONFLICT (source) DO UPDATE SET title = EXCLUDED.title
                RETURNING id
                """,
                (title, source),
            )
            document_id = cur.fetchone()[0]
            cur.execute("DELETE FROM rag.chunks WHERE document_id = %s", (document_id,))
            cur.executemany(
                """
                INSERT INTO rag.chunks (document_id, ordinal, heading, content, embedding)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (document_id, c.ordinal, c.heading, c.text, str(v))
                    for c, v in zip(chunks, vectors)
                ],
            )
        conn.commit()

    log.info("ingested %s: %d chunks", source, len(chunks))
    return {"document_id": document_id, "chunks": len(chunks)}
