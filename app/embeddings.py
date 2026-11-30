"""Pluggable embedding layer.

Two backends:

  fastembed  -> ONNX on CPU, no PyTorch. This is what goes to production.
                Chosen over sentence-transformers because that one drags in
                torch (~2 GB) and, while a Lambda container image may go up to
                10 GB, it starts painfully slowly with torch. The quantized
                fastembed model weighs ~120 MB.

  hashing    -> deterministic, no downloads, no network. For tests and CI.
                NOT for production: it has no semantics, only lexical overlap.

Switched with the EMBEDDER variable. The rest of the code does not notice.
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
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder(Embedder):
    """The real model. Downloads the weights once and caches them on disk."""

    def __init__(self, model_name: str, dim: int):
        from fastembed import TextEmbedding  # lazy import: tests do not need it

        self._model = TextEmbedding(model_name=model_name)
        self.dim = dim
        # E5-family models require different prefixes for documents and queries.
        # paraphrase-multilingual does not use them. This guards against the
        # silent bug of mixing both and degrading recall with nothing failing.
        self._is_e5 = "e5" in model_name.lower()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._is_e5:
            texts = [f"passage: {t}" for t in texts]
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        if self._is_e5:
            text = f"query: {text}"
        return next(iter(self._model.embed([text]))).tolist()


class HashingEmbedder(Embedder):
    """Hashes word n-grams into a fixed vector, L2-normalized.

    Deterministic and offline. It reproduces the real embedder's contract
    (same dimension, unit vectors) so schema, index, search and ordering can
    be tested without downloading weights.
    """

    def __init__(self, dim: int):
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        words = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
        unigrams = words
        bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
        return unigrams + bigrams

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in self._tokens(text):
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "big") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0
            v[idx] += sign
        norm = math.sqrt(sum(x * x for x in v))
        if norm == 0.0:
            # A zero vector breaks cosine distance in pgvector. Anchor to an axis.
            v[0] = 1.0
            return v
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Singleton. Loading the model per request would cost ~2 s per call."""
    if settings.embedder == "hashing":
        return HashingEmbedder(settings.embedding_dim)
    if settings.embedder == "fastembed":
        return FastEmbedEmbedder(settings.embedding_model, settings.embedding_dim)
    raise ValueError(f"Unknown EMBEDDER: {settings.embedder!r}")
