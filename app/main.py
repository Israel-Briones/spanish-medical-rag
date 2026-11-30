"""API HTTP del servicio. Es lo que consume tu chatbot o backend."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import db
from .agent import responder
from .config import settings
from .embeddings import get_embedder
from .ingest import ingestar
from .retrieval import buscar

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("rag")


@lru_cache(maxsize=1)
def cliente_claude():
    if not settings.anthropic_api_key:
        raise HTTPException(503, "ANTHROPIC_API_KEY no configurada")
    from anthropic import Anthropic

    return Anthropic(api_key=settings.anthropic_api_key).messages


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.inicializar(settings.embedding_dim)
    db.verificar_dimension(settings.embedding_dim)
    # Cargar el modelo al arrancar, no en la primera request: si no, el primer
    # usuario paga ~2 s de carga del modelo.
    get_embedder()
    log.info("listo | embedder=%s dim=%s", settings.embedder, settings.embedding_dim)
    yield


app = FastAPI(title="RAG Médico en Español", version="1.0.0", lifespan=lifespan)


class DocumentoIn(BaseModel):
    titulo: str
    fuente: str = Field(description="Identificador único; reingestar reemplaza sus chunks")
    markdown: str


class ConsultaIn(BaseModel):
    pregunta: str
    paciente_id: str | None = None


@app.get("/salud")
def salud():
    with db.conexion() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM rag.chunks")
        chunks = cur.fetchone()[0]
    return {
        "ok": True,
        "embedder": settings.embedder,
        "modelo": settings.embedding_model,
        "dim": settings.embedding_dim,
        "chunks": chunks,
    }


@app.post("/ingestar")
def endpoint_ingestar(doc: DocumentoIn):
    return ingestar(doc.titulo, doc.fuente, doc.markdown)


@app.post("/buscar")
def endpoint_buscar(pregunta: str = Body(..., embed=True), top_k: int | None = None):
    """Búsqueda cruda, sin LLM. Útil para evaluar el retrieval por separado:
    si el chunk correcto no aparece aquí, el problema no es el prompt."""
    resultados, ms = buscar(pregunta, top_k)
    return {
        "ms_busqueda": round(ms, 2),
        "resultados": [
            {"cita": r.cita, "distancia": round(r.distancia, 4), "texto": r.texto}
            for r in resultados
        ],
    }


@app.post("/consultar")
def endpoint_consultar(entrada: ConsultaIn):
    t0 = time.perf_counter()
    texto, traza = responder(entrada.pregunta, cliente_claude(), entrada.paciente_id)
    ms_total = (time.perf_counter() - t0) * 1000

    with db.conexion() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rag.consultas
                    (pregunta, ms_busqueda, ms_total, chunks_usados, pasos_agente,
                     tokens_entrada, tokens_salida)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    entrada.pregunta, int(traza.ms_busqueda), int(ms_total),
                    traza.chunks_usados, traza.pasos,
                    traza.tokens_entrada, traza.tokens_salida,
                ),
            )
        conn.commit()

    return {
        "respuesta": texto,
        "metricas": {
            "ms_total": round(ms_total, 1),
            "ms_busqueda": round(traza.ms_busqueda, 1),
            "pasos_agente": traza.pasos,
            "herramientas": traza.herramientas_usadas,
            "chunks_usados": traza.chunks_usados,
            "tokens_entrada": traza.tokens_entrada,
            "tokens_salida": traza.tokens_salida,
        },
        "fuentes": sorted(set(traza.citas)),
    }


@app.get("/metricas")
def metricas():
    """Percentiles reales. Estos son los números que se citan en entrevista."""
    with db.conexion() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT count(*),
                   percentile_disc(0.5) WITHIN GROUP (ORDER BY ms_total),
                   percentile_disc(0.95) WITHIN GROUP (ORDER BY ms_total),
                   percentile_disc(0.5) WITHIN GROUP (ORDER BY ms_busqueda),
                   avg(tokens_entrada)::int, avg(tokens_salida)::int
            FROM rag.consultas
            """
        )
        n, p50, p95, p50_busq, t_in, t_out = cur.fetchone()
    return {
        "consultas": n,
        "ms_total_p50": p50,
        "ms_total_p95": p95,
        "ms_busqueda_p50": p50_busq,
        "tokens_entrada_promedio": t_in,
        "tokens_salida_promedio": t_out,
    }
