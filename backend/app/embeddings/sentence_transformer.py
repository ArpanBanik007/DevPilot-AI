"""Lazy, thread-safe Sentence Transformer model wrapper."""

from __future__ import annotations

import math
from threading import Lock

from app.config import settings


class SentenceTransformerModel:
    def __init__(self) -> None:
        self._model = None
        self._load_lock = Lock()
        self._inference_lock = Lock()
        self.dimension = 384
        self.version = f"{settings.EMBEDDING_MODEL_NAME}@{settings.EMBEDDING_MODEL_REVISION}"

    def _get_model(self):
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer

                        model = SentenceTransformer(
                            settings.EMBEDDING_MODEL_NAME,
                            revision=settings.EMBEDDING_MODEL_REVISION,
                        )
                        model.eval()
                        dimension = model.get_embedding_dimension()
                        if dimension != self.dimension:
                            raise ValueError(
                                f"Embedding model dimension {dimension} does not match vector database dimension {self.dimension}"
                            )
                        self._model = model
                    except Exception as error:
                        raise EmbeddingModelError(
                            f"Could not load embedding model ({type(error).__name__})"
                        ) from error
        return self._model

    def encode(self, texts: list[str], batch_size: int) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        try:
            import torch

            with self._inference_lock, torch.inference_mode():
                vectors = model.encode(
                    texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
        except Exception as error:
            raise EmbeddingModelError(
                f"Could not generate embeddings ({type(error).__name__})"
            ) from error

        matrix = vectors.tolist() if hasattr(vectors, "tolist") else vectors
        if not isinstance(matrix, list) or len(matrix) != len(texts):
            raise EmbeddingModelError("Embedding model returned vectors with an unexpected shape")
        converted: list[list[float]] = []
        for row in matrix:
            if not isinstance(row, (list, tuple)) or len(row) != self.dimension:
                raise EmbeddingModelError("Embedding model returned vectors with an unexpected shape")
            vector = [float(value) for value in row]
            if not all(math.isfinite(value) for value in vector):
                raise EmbeddingModelError("Embedding model returned non-finite vector values")
            converted.append(vector)
        return converted


class EmbeddingModelError(RuntimeError):
    pass


_MODEL = SentenceTransformerModel()


def get_sentence_transformer() -> SentenceTransformerModel:
    return _MODEL
