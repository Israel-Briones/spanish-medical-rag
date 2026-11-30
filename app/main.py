"""HTTP API. This is what your chatbot or backend consumes."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import db
from .agent import answer
from .config import settings
from .embeddings import get_embedder
from .ingest import ingest
from .retrieval import search

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("rag")


@lru_cache(maxsize=1)
def claude_client():
    if not settings.anthropic_api_key:
        raise HTTPException(503, "ANTHROPIC_API_KEY is not configured")
    from anthropic import Anthropic

    return Anthropic(api_key=settings.anthropic_api_key).messages


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.initialize(settings.embedding_dim)
    db.check_dimension(settings.embedding_dim)
    # Load the model at startup, not on the first request: otherwise the first
    # user pays ~2 s of model loading.
    get_embedder()
    log.info("ready | embedder=%s dim=%s", settings.embedder, settings.embedding_dim)
    yield


app = FastAPI(title="Spanish Medical RAG", version="1.0.0", lifespan=lifespan)


class DocumentIn(BaseModel):
    title: str
    source: str = Field(description="Unique identifier; re-ingesting replaces its chunks")
    markdown: str


class QueryIn(BaseModel):
    question: str
    patient_id: str | None = None


@app.get("/health")
def health():
    with db.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM rag.chunks")
        chunks = cur.fetchone()[0]
    return {
        "ok": True,
        "embedder": settings.embedder,
        "model": settings.embedding_model,
        "dim": settings.embedding_dim,
        "chunks": chunks,
    }


@app.post("/ingest")
def ingest_endpoint(doc: DocumentIn):
    return ingest(doc.title, doc.source, doc.markdown)


@app.post("/search")
def search_endpoint(question: str = Body(..., embed=True), top_k: int | None = None):
    """Raw retrieval, no LLM. Useful for evaluating retrieval on its own: if the
    right chunk does not show up here, the problem is not the prompt."""
    results, ms = search(question, top_k)
    return {
        "search_ms": round(ms, 2),
        "results": [
            {"citation": r.citation, "distance": round(r.distance, 4), "text": r.text}
            for r in results
        ],
    }


@app.post("/query")
def query_endpoint(payload: QueryIn):
    t0 = time.perf_counter()
    text, trace = answer(payload.question, claude_client(), payload.patient_id)
    total_ms = (time.perf_counter() - t0) * 1000

    with db.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rag.queries
                    (question, search_ms, total_ms, chunks_used, agent_steps,
                     input_tokens, output_tokens)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    payload.question, int(trace.search_ms), int(total_ms),
                    trace.chunks_used, trace.steps,
                    trace.input_tokens, trace.output_tokens,
                ),
            )
        conn.commit()

    return {
        "answer": text,
        "metrics": {
            "total_ms": round(total_ms, 1),
            "search_ms": round(trace.search_ms, 1),
            "agent_steps": trace.steps,
            "tools": trace.tools_used,
            "chunks_used": trace.chunks_used,
            "input_tokens": trace.input_tokens,
            "output_tokens": trace.output_tokens,
        },
        "sources": sorted(set(trace.citations)),
    }


@app.get("/metrics")
def metrics():
    """Real percentiles. These are the numbers worth quoting."""
    with db.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT count(*),
                   percentile_disc(0.5) WITHIN GROUP (ORDER BY total_ms),
                   percentile_disc(0.95) WITHIN GROUP (ORDER BY total_ms),
                   percentile_disc(0.5) WITHIN GROUP (ORDER BY search_ms),
                   avg(input_tokens)::int, avg(output_tokens)::int
            FROM rag.queries
            """
        )
        n, p50, p95, p50_search, t_in, t_out = cur.fetchone()
    return {
        "queries": n,
        "total_ms_p50": p50,
        "total_ms_p95": p95,
        "search_ms_p50": p50_search,
        "avg_input_tokens": t_in,
        "avg_output_tokens": t_out,
    }
