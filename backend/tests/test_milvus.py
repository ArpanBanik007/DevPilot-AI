import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pymilvus import DataType
from pymilvus.exceptions import MilvusException

from app.db.milvus import (
    COLLECTION_NAME,
    MilvusConfigurationError,
    close_milvus_client,
    create_milvus_client,
    ensure_collection,
)


def run_immediate(coroutine):
    try:
        return coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Coroutine unexpectedly yielded")


class FakeSchema:
    def __init__(self):
        self.fields = []

    def add_field(self, name, datatype, **kwargs):
        self.fields.append((name, datatype, kwargs))


class FakeIndexParams:
    def __init__(self):
        self.indexes = []

    def add_index(self, **kwargs):
        self.indexes.append(kwargs)


class FakeClient:
    def __init__(self, exists=False):
        self.exists = exists
        self.schema = FakeSchema()
        self.indexes = FakeIndexParams()
        self.create_collection = AsyncMock()
        self.load_collection = AsyncMock()
        self.list_indexes = AsyncMock(return_value=[])
        self.create_index = AsyncMock()
        self.describe_collection = AsyncMock(return_value={"fields": [
            {"name": "id", "is_primary": True},
            {"name": "repo_id"}, {"name": "commit_id"}, {"name": "file_path"},
            {"name": "language"}, {"name": "symbol_name"}, {"name": "symbol_type"},
            {"name": "parent_symbol"}, {"name": "start_line"}, {"name": "end_line"},
            {"name": "vector", "params": {"dim": 384}},
        ]})
        self.has_collection = AsyncMock(return_value=exists)
        self.close = AsyncMock()

    def create_schema(self, **kwargs):
        return self.schema

    def prepare_index_params(self):
        return self.indexes


class MilvusTests(unittest.TestCase):
    def test_creates_384_cosine_collection_and_metadata_indexes(self):
        client = FakeClient()
        run_immediate(ensure_collection(client))
        client.create_collection.assert_awaited_once()
        kwargs = client.create_collection.await_args.kwargs
        self.assertEqual(kwargs["collection_name"], COLLECTION_NAME)
        self.assertEqual(client.schema.fields[-1][1], DataType.FLOAT_VECTOR)
        self.assertEqual(client.schema.fields[-1][2]["dim"], 384)
        self.assertEqual(client.indexes.indexes[0]["metric_type"], "COSINE")
        self.assertEqual(
            {item["field_name"] for item in client.indexes.indexes[1:]},
            {"repo_id", "commit_id"},
        )
        client.load_collection.assert_awaited_once_with(COLLECTION_NAME)

    def test_existing_collection_is_validated_and_loaded(self):
        client = FakeClient(exists=True)
        run_immediate(ensure_collection(client))
        client.create_collection.assert_not_awaited()
        client.create_index.assert_awaited_once()
        self.assertEqual(client.create_index.await_args.args[0], COLLECTION_NAME)
        client.load_collection.assert_awaited_once_with(COLLECTION_NAME)

    def test_rejects_incompatible_existing_vector_dimension(self):
        client = FakeClient(exists=True)
        client.describe_collection.return_value["fields"][-1]["params"]["dim"] = 768
        with self.assertRaises(MilvusConfigurationError):
            run_immediate(ensure_collection(client))

    def test_missing_configuration_does_not_create_client(self):
        with patch("app.db.milvus.settings.MILVUS_URI", None), \
             patch("app.db.milvus.settings.MILVUS_TOKEN", None), \
             patch("app.db.milvus.AsyncMilvusClient") as constructor:
            result = run_immediate(create_milvus_client())
        self.assertIsNone(result)
        constructor.assert_not_called()

    def test_connection_failure_closes_client_and_propagates(self):
        client = FakeClient()
        client.has_collection.side_effect = MilvusException(message="connection failed")
        with patch("app.db.milvus.settings.MILVUS_URI", "https://cluster.example"), \
             patch("app.db.milvus.settings.MILVUS_TOKEN", "test-token"), \
             patch("app.db.milvus.AsyncMilvusClient", return_value=client) as constructor:
            with self.assertRaises(MilvusException):
                run_immediate(create_milvus_client())
        constructor.assert_called_once_with(uri="https://cluster.example", token="test-token")
        client.close.assert_awaited_once()

    def test_close_is_safe_when_client_is_not_configured(self):
        run_immediate(close_milvus_client(None))


if __name__ == "__main__":
    unittest.main()
