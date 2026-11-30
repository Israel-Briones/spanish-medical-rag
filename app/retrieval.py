"""Similarity search over pgvector."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .config import settings
from .db import connection
from .embeddings import get_embedder


@dataclass
class Result:
    chunk_id: int
    title: str
    source: str
    heading: str | None
    text: str
    distance: float

    @property
    def citation(self) -> str:
        return f"{self.title} › {self.heading}" if self.heading else self.title


def search(question: str, top_k: int | None = None) -> tuple[list[Result], float]:
    """Returns (results, search_ms).

    `<=>` is pgvector's cosine distance operator and the one the HNSW index was
    built for with vector_cosine_ops. Using a different operator (`<->`, L2)
    would make the planner ignore the index and fall back to a seq scan.
    """
    top_k = top_k or settings.top_k
    vector = get_embedder().embed_query(question)

    t0 = time.perf_counter()
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, d.title, d.source, c.heading, c.content,
                   c.embedding <=> %s::vector AS distance
            FROM rag.chunks c
            JOIN rag.documents d ON d.id = c.document_id
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (str(vector), str(vector), top_k),
        )
        rows = cur.fetchall()
    ms = (time.perf_counter() - t0) * 1000

    results = [
        Result(
            chunk_id=r[0], title=r[1], source=r[2],
            heading=r[3], text=r[4], distance=float(r[5]),
        )
        for r in rows
        # Filtering by threshold matters: without it, an off-topic question
        # retrieves the 5 least-bad chunks and the model answers from them as
        # if they were relevant. An empty context beats a false one.
        if float(r[5]) <= settings.max_distance
    ]
    return results, ms


def build_context(results: list[Result]) -> str:
    """A numbered context block, so the model can cite its source."""
    if not results:
        return "(no relevant results in the knowledge base)"
    return "\n\n".join(
        f"[{i}] {r.citation}\n{r.text}" for i, r in enumerate(results, start=1)
    )
