"""End-to-end test: chunking -> pgvector -> retrieval -> agent loop.

Runs with no network and no API spend:
  EMBEDDER=hashing   -> downloads no weights
  FakeClient         -> emulates Claude's response, tool_use included

What is real here: the schema, the HNSW index, the vector INSERT, search via
`<=>`, and the full tool-calling loop.

What EMBEDDER=hashing CANNOT test is retrieval QUALITY. Measured: with hashing,
the question "how much paracetamol can an adult take" leaves the Paracetamol
chunk in 3rd place (dist 0.9464) behind Fever (0.9305), and an off-topic
question scores better (0.7841) than an on-topic one. That is the expected
behaviour of a hash with no semantics, which is why the quality tests only run
with EMBEDDER=fastembed.

Usage:  python -m tests.test_pipeline                    # plumbing, offline
        EMBEDDER=fastembed python -m tests.test_pipeline # + quality, downloads weights
"""
from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("EMBEDDER", "hashing")
if os.environ["EMBEDDER"] == "hashing":
    # The hash yields distances of ~0.78–0.97 for everything. With the
    # production threshold (0.75) no result would survive and the plumbing
    # could not be tested at all.
    os.environ.setdefault("MAX_DISTANCE", "2.0")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app import db                               # noqa: E402
from app.agent import TOOLS, answer              # noqa: E402
from app.chunking import split                   # noqa: E402
from app.config import settings                  # noqa: E402
from app.ingest import ingest                    # noqa: E402
from app.retrieval import build_context, search   # noqa: E402

SEED = pathlib.Path(__file__).resolve().parents[1] / "seed" / "contenido_medico.md"


# --- test double for the Claude client -----------------------------------------

class Block:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Usage:
    def __init__(self, i, o):
        self.input_tokens, self.output_tokens = i, o


class Response:
    def __init__(self, content, stop_reason, usage=(100, 50)):
        self.content = content
        self.stop_reason = stop_reason
        self.usage = Usage(*usage)


class FakeClient:
    """First turn asks for the tool; second turn answers from the context."""

    def __init__(self, query="dosis de paracetamol en adultos"):
        self.query = query
        self.calls = 0
        self.context_received = ""

    def create(self, **kw):
        self.calls += 1
        if self.calls == 1:
            return Response(
                [Block(type="tool_use", id="tu_1", name="search_knowledge_base",
                       input={"query": self.query})],
                stop_reason="tool_use",
            )
        last = kw["messages"][-1]["content"]
        self.context_received = str(last[0]["content"])
        return Response(
            [Block(type="text", text="De 500 a 1000 mg cada 6 a 8 horas, "
                                     "máximo 4 g al día [1].")],
            stop_reason="end_turn",
        )


# --- tests ---------------------------------------------------------------------

def test_chunking_respects_headings():
    chunks = split(SEED.read_text(encoding="utf-8"), settings.chunk_chars,
                   settings.chunk_overlap)
    assert chunks, "produced no chunks"
    assert all(len(c.text) <= settings.chunk_chars * 1.6 for c in chunks), \
        "some chunks are disproportionate"
    headings = {c.heading for c in chunks if c.heading}
    assert "Paracetamol" in headings and "Ibuprofeno" in headings
    one = next(c for c in chunks if c.heading == "Paracetamol")
    assert one.text_to_embed.startswith("Paracetamol"), \
        "the heading must be part of the embedded text"
    return chunks


def test_ingestion_is_idempotent():
    md = SEED.read_text(encoding="utf-8")
    a = ingest("Sample medical guide", "seed/contenido_medico.md", md)
    b = ingest("Sample medical guide", "seed/contenido_medico.md", md)
    assert a["chunks"] == b["chunks"], "re-ingesting changed the count"
    with db.connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM rag.chunks")
        total = cur.fetchone()[0]
    assert total == a["chunks"], f"duplicated ingestion: {total} != {a['chunks']}"
    return a["chunks"]


def test_vector_search_works():
    """Retrieval plumbing: returns results, respects top_k and orders
    monotonically by distance. Says nothing about semantic quality."""
    results, ms = search("cuánto paracetamol puede tomar un adulto al día")
    assert results, "retrieved nothing (is MAX_DISTANCE too low for this embedder?)"
    assert len(results) <= settings.top_k, "ignored top_k"
    distances = [r.distance for r in results]
    assert distances == sorted(distances), f"wrong ordering: {distances}"
    assert all(0.0 <= d <= 2.0 for d in distances), "cosine distance out of range"
    return results, ms


def test_retrieval_quality():
    """Only with the real model. With hashing this fails by design."""
    if settings.embedder != "fastembed":
        return None
    cases = [
        ("cuánto paracetamol puede tomar un adulto al día", "Paracetamol"),
        ("me duele la cabeza de un solo lado y me molesta la luz", "Dolor de cabeza"),
        ("qué tomo si tengo gastritis", "Ibuprofeno"),
        ("mi presión salió en 185 sobre 120", "Hipertensión"),
    ]
    failures = []
    for question, expected in cases:
        results, _ = search(question)
        citations = [r.citation for r in results]
        if not any(expected in c for c in citations):
            failures.append((question, expected, citations))
    assert not failures, f"expected chunk missing from top-{settings.top_k}: {failures}"
    return len(cases)


def test_threshold_drops_irrelevant():
    results, _ = search("cómo configurar un router de fibra óptica")
    assert len(results) <= settings.top_k
    if settings.embedder == "fastembed":
        assert not results, \
            f"an off-topic question passed the threshold: {[r.citation for r in results]}"
    return [r.citation for r in results]


def test_agent_loop():
    client = FakeClient()
    text, trace = answer("¿Cuánto paracetamol puedo tomar?", client)
    assert client.calls == 2, f"the loop ran {client.calls} times, expected 2"
    assert trace.tools_used == ["search_knowledge_base"]
    assert trace.chunks_used > 0, "the agent received no context"
    assert "Paracetamol" in client.context_received, \
        "the injected context does not contain the right section"
    assert trace.input_tokens == 200 and trace.output_tokens == 100, \
        "token usage was not accumulated across both turns"
    assert text
    return text, trace


def test_agent_stops_on_infinite_loop():
    class Stubborn:
        calls = 0

        def create(self, **kw):
            self.calls += 1
            return Response(
                [Block(type="tool_use", id=f"tu_{self.calls}",
                       name="search_knowledge_base", input={"query": "x"})],
                stop_reason="tool_use",
            )

    stubborn = Stubborn()
    text, trace = answer("loop", stubborn)
    assert trace.steps == settings.max_agent_steps, \
        f"step budget not respected: {trace.steps}"
    assert "no pude completar" in text.lower()
    return trace.steps


def test_failing_tool_does_not_kill_the_query():
    def broken_runner(name, args, trace):
        raise RuntimeError("Postgres went down")

    client = FakeClient()
    text, trace = answer("x", client, tools=TOOLS, runner=broken_runner)
    assert text, "the exception escaped instead of becoming an error tool_result"
    return text


def test_empty_context_is_explicit():
    assert "no relevant results" in build_context([])


if __name__ == "__main__":
    db.initialize(settings.embedding_dim)
    db.check_dimension(settings.embedding_dim)

    print(f"embedder={settings.embedder} dim={settings.embedding_dim}\n")

    chunks = test_chunking_respects_headings()
    print(f"[ok] chunking: {len(chunks)} chunks, headings preserved")

    n = test_ingestion_is_idempotent()
    print(f"[ok] idempotent ingestion: {n} chunks after two runs")

    results, ms = test_vector_search_works()
    print(f"[ok] vector search: {ms:.1f} ms, {len(results)} results, monotonic order")
    for r in results:
        print(f"        {r.distance:.4f}  {r.citation}")

    n_cases = test_retrieval_quality()
    if n_cases is None:
        print("[--] retrieval quality: SKIPPED (requires EMBEDDER=fastembed)")
    else:
        print(f"[ok] retrieval quality: {n_cases}/{n_cases} cases with the real model")

    citations = test_threshold_drops_irrelevant()
    print(f"[ok] off-topic threshold: {len(citations)} results survived")

    text, trace = test_agent_loop()
    print(f"[ok] agent: {trace.steps} steps, tools={trace.tools_used}, "
          f"chunks={trace.chunks_used}, tokens={trace.input_tokens}/{trace.output_tokens}")
    print(f"        answer: {text}")

    steps = test_agent_stops_on_infinite_loop()
    print(f"[ok] step budget respected: stopped at {steps}")

    test_failing_tool_does_not_kill_the_query()
    print("[ok] failing tool degrades to an error tool_result")

    test_empty_context_is_explicit()
    print("[ok] empty context is explicit\n")
    print("ALL GREEN")
