# Multi-stage: wheels are built in the builder and the final image carries only
# the runtime. Without this the image drags gcc and headers along (~400 MB extra).

# ---------- builder ----------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements.txt .
RUN pip wheel --wheel-dir /wheels -r requirements.txt

# ---------- runtime ----------
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    # Where fastembed caches the weights. It has to be writable, and in an
    # immutable image it is better preloaded at build time (see the RUN below).
    FASTEMBED_CACHE_PATH=/opt/models \
    EMBEDDER=fastembed

COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels requirements.txt

WORKDIR /app
COPY app/ ./app/
COPY seed/ ./seed/

# Preload the model weights into the image. Without this, the first container
# to start downloads them from HuggingFace: ~15 s of cold start and a runtime
# network dependency that should not exist.
RUN python -c "from fastembed import TextEmbedding; \
TextEmbedding(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')" \
    && chmod -R a+rX /opt/models

# Unprivileged user.
RUN useradd --create-home --uid 10001 service
USER service

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4).status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
