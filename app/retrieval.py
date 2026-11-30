"""Búsqueda por similitud en pgvector."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .config import settings
from .db import conexion
from .embeddings import get_embedder


@dataclass
class Resultado:
    chunk_id: int
    titulo: str
    fuente: str
    encabezado: str | None
    texto: str
    distancia: float

    @property
    def cita(self) -> str:
        return f"{self.titulo} › {self.encabezado}" if self.encabezado else self.titulo


def buscar(pregunta: str, top_k: int | None = None) -> tuple[list[Resultado], float]:
    """Devuelve (resultados, ms_busqueda).

    `<=>` es el operador de distancia coseno de pgvector y es el que usa el
    índice HNSW creado con vector_cosine_ops. Usar otro operador (`<->`, L2)
    haría que el planner ignore el índice y haga seq scan.
    """
    top_k = top_k or settings.top_k
    vector = get_embedder().embed_query(pregunta)

    t0 = time.perf_counter()
    with conexion() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, d.titulo, d.fuente, c.encabezado, c.texto,
                   c.embedding <=> %s::vector AS distancia
            FROM rag.chunks c
            JOIN rag.documentos d ON d.id = c.documento_id
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (str(vector), str(vector), top_k),
        )
        filas = cur.fetchall()
    ms = (time.perf_counter() - t0) * 1000

    resultados = [
        Resultado(
            chunk_id=f[0], titulo=f[1], fuente=f[2],
            encabezado=f[3], texto=f[4], distancia=float(f[5]),
        )
        for f in filas
        # Filtrar por umbral importa: sin esto, una pregunta fuera de tema
        # recupera los 5 chunks menos malos y el modelo responde con ellos
        # como si fueran relevantes. Mejor contexto vacío que contexto falso.
        if float(f[5]) <= settings.max_distance
    ]
    return resultados, ms


def armar_contexto(resultados: list[Resultado]) -> str:
    """Bloque de contexto numerado, para que el modelo pueda citar la fuente."""
    if not resultados:
        return "(sin resultados relevantes en la base de conocimiento)"
    return "\n\n".join(
        f"[{i}] {r.cita}\n{r.texto}" for i, r in enumerate(resultados, start=1)
    )
