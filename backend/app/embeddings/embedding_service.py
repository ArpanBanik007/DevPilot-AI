"""Application-facing, batched text embedding service."""

import asyncio

from app.config import settings
from app.embeddings.sentence_transformer import (
    EmbeddingModelError,
    get_sentence_transformer,
)


class EmbeddingService:
    @property
    def dimension(self) -> int:
        return get_sentence_transformer().dimension

    @property
    def model_version(self) -> str:
        return get_sentence_transformer().version

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        normalized = [text.strip() for text in texts if isinstance(text, str) and text.strip()]
        if not normalized:
            return []
        try:
            return await asyncio.to_thread(
                get_sentence_transformer().encode,
                normalized,
                settings.EMBEDDING_BATCH_SIZE,
            )
        except EmbeddingModelError:
            raise
        except Exception as error:
            raise EmbeddingModelError(
                f"Embedding service failed ({type(error).__name__})"
            ) from error

    async def embed_text(self, text: str) -> list[float] | None:
        vectors = await self.embed_texts([text] if isinstance(text, str) else [])
        return vectors[0] if vectors else None


embedding_service = EmbeddingService()
