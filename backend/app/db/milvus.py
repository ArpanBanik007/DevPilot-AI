"""Async Milvus/Zilliz client and collection lifecycle helpers."""

from __future__ import annotations

from pymilvus import AsyncMilvusClient, DataType

from app.config import settings

VECTOR_SIZE = 384
COLLECTION_NAME = "developerpilot_code_chunks"
VECTOR_FIELD = "vector"
INDEXED_FIELDS = (
    "repo_id", "commit_id", "file_path", "language", "symbol_name",
    "symbol_type", "parent_symbol", "start_line", "end_line",
)


class MilvusConfigurationError(RuntimeError):
    """Milvus is missing configuration or has an incompatible collection."""


def _collection_schema(client: AsyncMilvusClient):
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("chunk_id", DataType.VARCHAR, max_length=64)
    schema.add_field("repo_id", DataType.VARCHAR, max_length=64)
    schema.add_field("commit_id", DataType.VARCHAR, max_length=128)
    schema.add_field("file_path", DataType.VARCHAR, max_length=2048)
    schema.add_field("language", DataType.VARCHAR, max_length=128)
    schema.add_field("symbol_name", DataType.VARCHAR, max_length=1024)
    schema.add_field("symbol_type", DataType.VARCHAR, max_length=128)
    schema.add_field("parent_symbol", DataType.VARCHAR, max_length=1024)
    schema.add_field("start_line", DataType.INT64)
    schema.add_field("end_line", DataType.INT64)
    schema.add_field("content", DataType.VARCHAR, max_length=65535)
    schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=VECTOR_SIZE)
    return schema


async def ensure_collection(client: AsyncMilvusClient) -> None:
    if not await client.has_collection(COLLECTION_NAME):
        schema = _collection_schema(client)
        indexes = client.prepare_index_params()
        indexes.add_index(
            field_name=VECTOR_FIELD,
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        for field_name in ("repo_id", "commit_id"):
            indexes.add_index(field_name=field_name, index_type="INVERTED")
        await client.create_collection(
            collection_name=COLLECTION_NAME,
            schema=schema,
            index_params=indexes,
        )
    else:
        description = await client.describe_collection(COLLECTION_NAME)
        fields = {field["name"]: field for field in description.get("fields", [])}
        vector = fields.get(VECTOR_FIELD)
        try:
            vector_dimension = int(vector.get("params", {}).get("dim", 0)) if vector else 0
        except (TypeError, ValueError):
            vector_dimension = 0
        if vector_dimension != VECTOR_SIZE:
            raise MilvusConfigurationError(
                "Existing Milvus collection must have a 384-dimensional vector field named 'vector'"
            )
        if fields.get("id", {}).get("is_primary") is not True:
            raise MilvusConfigurationError("Existing Milvus collection must use 'id' as its primary field")
        missing = set(INDEXED_FIELDS) - fields.keys()
        if missing:
            raise MilvusConfigurationError(
                "Existing Milvus collection is missing required metadata fields: "
                + ", ".join(sorted(missing))
            )
        expected_indexes = {
            VECTOR_FIELD: {"index_type": "AUTOINDEX", "metric_type": "COSINE"},
            "repo_id": {"index_type": "INVERTED"},
            "commit_id": {"index_type": "INVERTED"},
        }
        index_params = client.prepare_index_params()
        missing_indexes = []
        for field_name, params in expected_indexes.items():
            if not await client.list_indexes(COLLECTION_NAME, field_name=field_name):
                index_params.add_index(field_name=field_name, **params)
                missing_indexes.append(field_name)
        if missing_indexes:
            await client.create_index(COLLECTION_NAME, index_params)
    await client.load_collection(COLLECTION_NAME)


async def create_milvus_client() -> AsyncMilvusClient | None:
    uri = (settings.MILVUS_URI or "").strip()
    token = (settings.MILVUS_TOKEN or "").strip()
    if not uri and not token:
        return None
    if not uri or not token:
        raise MilvusConfigurationError("Set both MILVUS_URI and MILVUS_TOKEN to configure Zilliz Cloud")
    client = AsyncMilvusClient(uri=uri, token=token)
    try:
        await ensure_collection(client)
    except Exception:
        await client.close()
        raise
    return client


async def close_milvus_client(client: AsyncMilvusClient | None) -> None:
    if client is not None:
        await client.close()
