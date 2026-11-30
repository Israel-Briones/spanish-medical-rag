"""Capa de embeddings intercambiable.

Dos backends:

  fastembed  -> ONNX en CPU, sin PyTorch. Es lo que va a producción.
                Elegido sobre sentence-transformers porque sentence-transformers
                arrastra torch (~2 GB) y una imagen de Lambda tiene límite de 10 GB
                pero arranca lentísimo con torch. fastembed quantizado pesa ~120 MB.

  hashing    -> determinista, sin descargas ni red. Para tests y CI.
                NO usar en producción: no tiene semántica, solo solapamiento léxico.

Se cambia con la variable EMBEDDER. El resto del código no se entera.
"""
from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from functools import lru_cache

from .config import settings


class Embedder(ABC):
    dim: int

    @abstractmethod
    def embed_documents(self, textos: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, texto: str) -> list[float]: ...


class FastEmbedEmbedder(Embedder):
    """Modelo real. Descarga los pesos la primera vez y los cachea en disco."""

    def __init__(self, nombre_modelo: str, dim: int):
        from fastembed import TextEmbedding  # import perezoso: tests no lo necesitan

        self._modelo = TextEmbedding(model_name=nombre_modelo)
        self.dim = dim
        # Los modelos familia E5 exigen prefijos distintos para documento y consulta.
        # paraphrase-multilingual no los usa. Esto evita el bug silencioso de
        # mezclar ambos y degradar el recall sin que nada falle.
        self._es_e5 = "e5" in nombre_modelo.lower()

    def embed_documents(self, textos: list[str]) -> list[list[float]]:
        if self._es_e5:
            textos = [f"passage: {t}" for t in textos]
        return [v.tolist() for v in self._modelo.embed(textos)]

    def embed_query(self, texto: str) -> list[float]:
        if self._es_e5:
            texto = f"query: {texto}"
        return next(iter(self._modelo.embed([texto]))).tolist()


class HashingEmbedder(Embedder):
    """Hashing de n-gramas de palabras a un vector fijo, normalizado L2.

    Determinista y sin red. Reproduce el contrato del embedder real
    (misma dimensión, vectores unitarios) para poder probar schema,
    índice, búsqueda y ranking sin descargar pesos.
    """

    def __init__(self, dim: int):
        self.dim = dim

    @staticmethod
    def _tokens(texto: str) -> list[str]:
        palabras = re.findall(r"\w+", texto.lower(), flags=re.UNICODE)
        unigramas = palabras
        bigramas = [f"{a}_{b}" for a, b in zip(palabras, palabras[1:])]
        return unigramas + bigramas

    def _vector(self, texto: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in self._tokens(texto):
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "big") % self.dim
            signo = 1.0 if h[4] & 1 else -1.0
            v[idx] += signo
        norma = math.sqrt(sum(x * x for x in v))
        if norma == 0.0:
            # Vector nulo rompe la distancia coseno en pgvector. Se ancla a un eje.
            v[0] = 1.0
            return v
        return [x / norma for x in v]

    def embed_documents(self, textos: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in textos]

    def embed_query(self, texto: str) -> list[float]:
        return self._vector(texto)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Singleton. Cargar el modelo en cada request costaría ~2 s por llamada."""
    if settings.embedder == "hashing":
        return HashingEmbedder(settings.embedding_dim)
    if settings.embedder == "fastembed":
        return FastEmbedEmbedder(settings.embedding_model, settings.embedding_dim)
    raise ValueError(f"EMBEDDER desconocido: {settings.embedder!r}")
