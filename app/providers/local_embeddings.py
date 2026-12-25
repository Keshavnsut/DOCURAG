"""Lazy, local CPU embeddings for semantic search."""

from __future__ import annotations

import math
from threading import Lock
from typing import Any

from app.config import Settings


class EmbeddingError(RuntimeError):
    """Raised when the local embedding model cannot produce valid vectors."""


class LocalEmbeddingProvider:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model: Any | None = None
        self._model_lock = Lock()
        self._inference_lock = Lock()

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                try:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(
                        model_name=self.settings.embedding_model,
                        threads=1,
                    )
                except Exception as error:
                    raise EmbeddingError(
                        f"Local embedding model could not load ({type(error).__name__})."
                    ) from error
        return self._model

    def _validate(self, raw_vectors, expected_count: int) -> list[list[float]]:
        try:
            vectors = [list(map(float, vector)) for vector in raw_vectors]
        except Exception as error:
            raise EmbeddingError("Local embedding model returned invalid vectors.") from error
        if len(vectors) != expected_count:
            raise EmbeddingError("Local embedding model returned an unexpected vector count.")
        if any(len(vector) != self.settings.embedding_dimensions for vector in vectors):
            raise EmbeddingError("Local embedding model returned an unexpected vector dimension.")
        if any(not math.isfinite(value) for vector in vectors for value in vector):
            raise EmbeddingError("Local embedding model returned a non-finite vector value.")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            with self._inference_lock:
                model = self._get_model()
                raw_vectors = model.embed(texts, batch_size=self.settings.embedding_batch_size)
                return self._validate(raw_vectors, len(texts))
        except EmbeddingError:
            raise
        except Exception as error:
            raise EmbeddingError(
                f"Local document embedding failed ({type(error).__name__})."
            ) from error

    def embed_query(self, text: str) -> list[float]:
        try:
            with self._inference_lock:
                model = self._get_model()
                raw_vectors = model.query_embed(text)
                vectors = self._validate(raw_vectors, 1)
                return vectors[0]
        except EmbeddingError:
            raise
        except Exception as error:
            raise EmbeddingError(
                f"Local query embedding failed ({type(error).__name__})."
            ) from error
