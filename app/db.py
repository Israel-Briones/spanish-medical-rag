"""Pool de conexiones y schema.

El schema se crea solo si no existe, de forma idempotente, para que el servicio
pueda arrancar contra un Postgres limpio sin un paso de migración manual.
Todo vive en el esquema `rag` para no tocar las tablas de MiMédico.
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
def conexion():
    with get_pool().connection() as conn:
        yield conn


DDL = """
CREATE SCHEMA IF NOT EXISTS rag;

CREATE TABLE IF NOT EXISTS rag.documentos (
    id          BIGSERIAL PRIMARY KEY,
    titulo      TEXT NOT NULL,
    fuente      TEXT NOT NULL,
    creado_en   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (fuente)
);

CREATE TABLE IF NOT EXISTS rag.chunks (
    id            BIGSERIAL PRIMARY KEY,
    documento_id  BIGINT NOT NULL REFERENCES rag.documentos(id) ON DELETE CASCADE,
    orden         INT NOT NULL,
    encabezado    TEXT,
    texto         TEXT NOT NULL,
    embedding     vector({dim}) NOT NULL,
    UNIQUE (documento_id, orden)
);

-- Log de consultas. Sin esto no hay forma de saber la latencia real ni el costo
-- por consulta, y son justo los números que hay que poder citar.
CREATE TABLE IF NOT EXISTS rag.consultas (
    id              BIGSERIAL PRIMARY KEY,
    pregunta        TEXT NOT NULL,
    ms_busqueda     INT,
    ms_total        INT,
    chunks_usados   INT,
    pasos_agente    INT,
    tokens_entrada  INT,
    tokens_salida   INT,
    creado_en       TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# HNSW sobre distancia coseno.
#   Se usa HNSW y no IVFFlat porque IVFFlat necesita que la tabla ya tenga datos
#   representativos para entrenar las listas; HNSW se construye incremental y no
#   degrada cuando se ingesta contenido nuevo poco a poco, que es el caso aquí.
#   Costo: más RAM y escritura más lenta. A este volumen no importa.
DDL_INDICE = """
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON rag.chunks USING hnsw (embedding vector_cosine_ops);
"""


def inicializar(dim: int) -> None:
    with conexion() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(DDL.format(dim=dim))
            cur.execute(DDL_INDICE)
        conn.commit()
    log.info("schema rag listo (dim=%s)", dim)


def verificar_dimension(dim: int) -> None:
    """Falla al arrancar si el schema existente tiene otra dimensión.

    Cambiar de modelo de embeddings cambia la dimensión. Sin esta verificación
    el INSERT fallaría en caliente, a mitad de una ingesta, en vez de al arrancar.
    """
    with conexion() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT a.atttypmod
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'rag' AND c.relname = 'chunks' AND a.attname = 'embedding'
            """
        )
        fila = cur.fetchone()
    if fila and fila[0] not in (-1, dim):
        raise RuntimeError(
            f"La tabla rag.chunks tiene vector({fila[0]}) pero EMBEDDING_DIM={dim}. "
            "Cambiaste de modelo: hay que reingestar. "
            "DROP TABLE rag.chunks; y volver a correr /ingestar."
        )
