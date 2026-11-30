# Spanish Medical RAG

Retrieval service for medical information in Spanish: semantic search over
pgvector plus a tool-calling agent on Claude. It exposes an HTTP API so an
existing chatbot or assistant can delegate information lookup to it.

It is deliberately separate from the main backend: the RAG and embedding
ecosystem lives in Python, and isolating this layer means it can be deployed
and scaled without touching the service that handles users.

```
your chatbot / backend
       │
       ▼
   HTTP  ──▶  this service (FastAPI)
                     │
              ┌──────┴───────┐
              ▼              ▼
     pgvector (Postgres)   Claude Sonnet
     cosine search         tool-calling loop
     HNSW index
```

> The API, the prompts and the seed content are in Spanish by design — the
> target users are Spanish-speaking. Code comments are in Spanish as well.

## What it does

1. **Ingestion** — splits content into chunks along Markdown headings, embeds
   them and stores them in `pgvector`. Idempotent per source.
2. **Retrieval** — cosine distance search with an HNSW index, top-k with a
   distance threshold that drops irrelevant matches.
3. **Agent** — a tool-calling loop on Claude with three tools (search the
   knowledge base, look up patient history, schedule a reminder). The model
   decides which to use and how often; the loop stops at 6 steps.
4. **Metrics** — every query logs latency, chunks used, agent steps and tokens.
   `/metricas` returns p50 and p95.

## Design decisions

**pgvector over Pinecone/Qdrant.** The project already runs on Postgres.
pgvector is an extension of that same server: no new infrastructure, no extra
vendor, chunks live next to application data and are backed up by the same
`pg_dump`. A dedicated vector service earns its place at millions of vectors,
or when large-scale metadata filtering is needed. Neither applies here.

**HNSW over IVFFlat.** IVFFlat needs representative data to train its lists,
and here content is loaded incrementally. HNSW builds incrementally and does
not degrade as new content is ingested. It costs more RAM and slower writes —
irrelevant at this volume.

**fastembed (ONNX) over sentence-transformers.** sentence-transformers pulls in
PyTorch: ~2 GB of image and a very slow cold start. fastembed runs the same
model through ONNX on CPU, and the quantized model is ~120 MB. For a container
image that has to start fast, that is the difference between viable and not.

**Local embeddings over an API.** API cost per embedding: zero. On a full
initial ingestion that is the difference between a few dollars and nothing, and
it removes an external dependency from the critical path.

**Multilingual model.** All content and all queries are in Spanish.
`paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensions.

**Heading inside the embedding.** A chunk reading "take every 8 hours" will not
match "paracetamol dosage" once it loses its heading. The heading is stored
separately and concatenated before embedding.

**Distance threshold.** Without one, an off-topic question retrieves the k
least-bad chunks and the model answers from them as if they were relevant. An
empty context beats a false one — and with medical content that is not an
aesthetic preference.

## Tests

```bash
python -m tests.test_pipeline                      # plumbing: no network, no API spend
EMBEDDER=fastembed python -m tests.test_pipeline   # + retrieval quality
```

The suite runs with `EMBEDDER=hashing`, a deterministic embedder that downloads
nothing, and verifies the schema, the index, vector inserts, search via `<=>`,
monotonic ordering, ingestion idempotency, the agent loop, the step budget and
graceful degradation when a tool fails.

What that embedder **cannot** verify is semantic quality. Measured: with
hashing, the question "how much paracetamol can an adult take" leaves the
Paracetamol chunk in 3rd place, and an off-topic question scores better than an
on-topic one. That is expected from a hash with no semantics, which is why the
quality tests only run with the real model.

### Last run

```
embedder=hashing dim=384
[ok] chunking: 7 chunks, headings preserved
[ok] idempotent ingestion: 7 chunks after two runs
[ok] vector search: 3.4 ms, 5 results, monotonic order
[--] retrieval quality: SKIPPED (requires EMBEDDER=fastembed)
[ok] off-topic threshold
[ok] agent: 2 steps, tools=['buscar_informacion'], chunks=5, tokens=200/100
[ok] step budget respected: stopped at 6
[ok] failing tool degrades to an error tool_result
[ok] empty context is explicit
ALL GREEN
```

Search latency measured over 7 chunks: **3–6 ms**. Not a representative number —
it has to be measured again against a full corpus.

## Running locally

With Docker:

```bash
cp .env.example .env        # set ANTHROPIC_API_KEY
docker compose up --build
```

Without Docker, against an existing Postgres:

```bash
pip install -r requirements.txt
export DATABASE_URL="postgresql://..."
uvicorn app.main:app --reload
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/salud` | Health: active model, chunks loaded |
| POST | `/ingestar` | Ingest a Markdown document |
| POST | `/buscar` | Raw retrieval, no LLM |
| POST | `/consultar` | RAG + agent, final answer |
| GET | `/metricas` | p50 / p95 latency and tokens |

`/buscar` exists so retrieval can be evaluated on its own: if the right chunk
does not show up there, the problem is not the prompt.

```bash
curl -X POST localhost:8000/ingestar -H 'Content-Type: application/json' \
  -d @- <<'JSON'
{"titulo":"Guía","fuente":"seed/contenido_medico.md","markdown":"# Fiebre\n..."}
JSON

curl -X POST localhost:8000/consultar -H 'Content-Type: application/json' \
  -d '{"pregunta":"¿cuánto paracetamol puedo tomar?","paciente_id":"123"}'
```

## Deploying to AWS

Lambda with a container image. At this volume it fits the free tier (1M
invocations and 400,000 GB-seconds per month). **Estimated figures, not yet
billed.**

```bash
aws ecr create-repository --repository-name spanish-medical-rag
aws ecr get-login-password | docker login --username AWS --password-stdin "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
docker build -t spanish-medical-rag .
docker tag spanish-medical-rag "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/spanish-medical-rag:latest"
docker push "$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/spanish-medical-rag:latest"
```

The image uses `uvicorn` as its CMD. For Lambda, add the AWS Lambda Web Adapter
as an extension and let it translate the event into HTTP, or swap the CMD for
the Runtime Interface Client. The same image runs unchanged on Cloud Run, App
Runner, Fargate, or any PaaS that accepts containers.

`DATABASE_URL` and `ANTHROPIC_API_KEY` belong in Secrets Manager, not in the
function's environment variables.

## Roadmap

- [ ] Implement patient-history lookup against a real patient store
- [ ] Implement reminder scheduling against a real reminder system
- [ ] Calibrate `MAX_DISTANCE` against the real corpus and the real model
- [ ] Replace `seed/contenido_medico.md` with clinician-reviewed content
- [ ] Retrieval eval set: question/expected-chunk pairs, measuring recall@5 on
      every model or chunking change
- [ ] Cache embeddings for repeated queries

## Disclaimer

The content under `seed/` is sample text and is **not** validated clinical
material. The service provides orientation; it does not diagnose or prescribe.

## License

MIT — see [LICENSE](LICENSE).
