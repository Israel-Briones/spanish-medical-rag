# Multi-stage: las ruedas se compilan en el builder y la imagen final solo
# lleva el runtime. Sin esto la imagen arrastra gcc y headers (~400 MB extra).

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
    # Dónde cachea fastembed los pesos. Tiene que ser escribible y, en una
    # imagen inmutable, conviene precargarlo en build (ver RUN de abajo).
    FASTEMBED_CACHE_PATH=/opt/modelos \
    EMBEDDER=fastembed

COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels requirements.txt

WORKDIR /app
COPY app/ ./app/
COPY seed/ ./seed/

# Precargar los pesos del modelo en la imagen. Si no se hace, el primer
# contenedor que arranque los descarga de HuggingFace: ~15 s de cold start
# y una dependencia de red en runtime que no debería existir.
RUN python -c "from fastembed import TextEmbedding; \
TextEmbedding(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')" \
    && chmod -R a+rX /opt/modelos

# Usuario sin privilegios.
RUN useradd --create-home --uid 10001 servicio
USER servicio

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/salud',timeout=4).status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
