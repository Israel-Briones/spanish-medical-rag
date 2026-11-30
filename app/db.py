"""Connection pool and schema.

The schema is created idempotently if missing, so the service can start
against a clean Postgres with no manual migration step. Everything lives in
the `rag` schema so it does not collide with the host application's tables.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager

from psycopg_pool import ConnectionPool

from .config import settings

log = logging.getLogger(__name__)

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(settings.database_url, min_size=1, max_size=5, open=True)
    return _pool


@contextmanager
def connection():
    with get_pool().connection() as conn:
        yield conn


DDL = """
CREATE SCHEMA IF NOT EXISTS rag;

CREATE TABLE IF NOT EXISTS rag.documents (
    id          BIGSERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    source      TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source)
);

CREATE TABLE IF NOT EXISTS rag.chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT NOT NULL REFERENCES rag.documents(id) ON DELETE CASCADE,
    ordinal      INT NOT NULL,
    heading      TEXT,
    content      TEXT NOT NULL,
    embedding    vector({dim}) NOT NULL,
    UNIQUE (document_id, ordinal)
);

-- Query log. Without it there is no way to know real latency or cost per
-- query, and those are exactly the numbers worth being able to quote.
CREATE TABLE IF NOT EXISTS rag.queries (
    id             BIGSERIAL PRIMARY KEY,
    question       TEXT NOT NULL,
    search_ms      INT,
    total_ms       INT,
    chunks_used    INT,
    agent_steps    INT,
    input_tokens   INT,
    output_tokens  INT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# HNSW over cosine distance.
#   HNSW rather than IVFFlat because IVFFlat needs representative data up front
#   to train its lists; HNSW builds incrementally and does not degrade as new
#   content is ingested little by little, which is the case here.
#   Cost: more RAM and slower writes. Irrelevant at this volume.
DDL_INDEX = """
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON rag.chunks USING hnsw (embedding vector_cosine_ops);
"""


def initialize(dim: int) -> None:
    with connection() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(DDL.format(dim=dim))
            cur.execute(DDL_INDEX)
        conn.commit()
    log.info("rag schema ready (dim=%s)", dim)


def check_dimension(dim: int) -> None:
    """Fails at startup if the existing schema has a different dimension.

    Changing the embedding model changes the dimension. Without this check the
    INSERT would fail at runtime, halfway through an ingestion, instead of at
    startup.
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT a.atttypmod
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'rag' AND c.relname = 'chunks' AND a.attname = 'embedding'
            """
        )
        row = cur.fetchone()
    if row and row[0] not in (-1, dim):
        raise RuntimeError(
            f"rag.chunks holds vector({row[0]}) but EMBEDDING_DIM={dim}. "
            "You changed models: the content must be re-ingested. "
            "DROP TABLE rag.chunks; then call /ingest again."
        )
