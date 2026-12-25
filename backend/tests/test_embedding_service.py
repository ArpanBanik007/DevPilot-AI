import asyncio
from contextlib import nullcontext
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.embeddings.embedding_service import EmbeddingService
from app.embeddings.sentence_transformer import EmbeddingModelError, SentenceTransformerModel


def run_immediate(coroutine):
    try:
        return coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Coroutine unexpectedly yielded")


class FakeModel:
    def eval(self):
        return self

    def get_embedding_dimension(self):
        return 384

    def encode(self, texts, **kwargs):
        self.kwargs = kwargs
        return [[0.0] * 384 for _ in texts]


class EmbeddingTests(unittest.TestCase):
    def test_model_loads_once_and_returns_normalized_shape(self):
        model_wrapper = SentenceTransformerModel()
        fake = FakeModel()
        constructor = MagicMock(return_value=fake)
        module = SimpleNamespace(SentenceTransformer=constructor)
        torch_module = SimpleNamespace(inference_mode=nullcontext)
        with patch.dict(sys.modules, {"sentence_transformers": module, "torch": torch_module}):
            vectors = model_wrapper.encode(["function source"], batch_size=8)
            again = model_wrapper.encode(["query"], batch_size=4)
        self.assertEqual(constructor.call_count, 1)
        self.assertEqual(len(vectors[0]), 384)
        self.assertTrue(fake.kwargs["normalize_embeddings"])
        self.assertEqual(len(again), 1)

    def test_embedding_service_batches_and_handles_empty_values(self):
        service = EmbeddingService()
        async def immediate_to_thread(function, *args):
            return function(*args)

        with patch("app.embeddings.embedding_service.get_sentence_transformer") as get_model:
            get_model.return_value.encode.return_value = [[0.1] * 384, [0.2] * 384]
            with patch("app.embeddings.embedding_service.asyncio.to_thread", new=immediate_to_thread):
                vectors = run_immediate(service.embed_texts([" first ", "", "second"]))
                empty = run_immediate(service.embed_texts([" ", ""]))
        self.assertEqual(len(vectors), 2)
        self.assertEqual(empty, [])

    def test_embedding_shape_validation_rejects_bad_dimensions(self):
        wrapper = SentenceTransformerModel()
        wrapper._model = FakeModel()
        with patch.dict(sys.modules, {"torch": SimpleNamespace(inference_mode=nullcontext)}):
            # A malformed fake model is rejected before it can enter Milvus.
            wrapper._model.encode = lambda *args, **kwargs: [[0.0, 1.0]]
            with self.assertRaises(EmbeddingModelError):
                wrapper.encode(["bad vector"], batch_size=1)


if __name__ == "__main__":
    unittest.main()
