"""Ingesta: markdown -> chunks -> embeddings -> pgvector."""
from __future__ import annotations

import logging

from .chunking import partir
from .config import settings
from .db import conexion
from .embeddings import get_embedder

log = logging.getLogger(__name__)


def ingestar(titulo: str, fuente: str, markdown: str) -> dict:
    """Idempotente por `fuente`: reingestar el mismo documento reemplaza sus chunks.

    Sin esto, correr la ingesta dos veces duplica todo el contenido y el top-k
    se llena de copias del mismo chunk.
    """
    chunks = partir(markdown, settings.chunk_chars, settings.chunk_overlap)
    if not chunks:
        return {"documento_id": None, "chunks": 0}

    emb = get_embedder()
    vectores = emb.embed_documents([c.texto_para_embeber for c in chunks])

    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rag.documentos (titulo, fuente) VALUES (%s, %s)
                ON CONFLICT (fuente) DO UPDATE SET titulo = EXCLUDED.titulo
                RETURNING id
                """,
                (titulo, fuente),
            )
            documento_id = cur.fetchone()[0]
            cur.execute("DELETE FROM rag.chunks WHERE documento_id = %s", (documento_id,))
            cur.executemany(
                """
                INSERT INTO rag.chunks (documento_id, orden, encabezado, texto, embedding)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (documento_id, c.orden, c.encabezado, c.texto, str(v))
                    for c, v in zip(chunks, vectores)
                ],
            )
        conn.commit()

    log.info("ingestado %s: %d chunks", fuente, len(chunks))
    return {"documento_id": documento_id, "chunks": len(chunks)}
