"""Filtered Milvus semantic retrieval."""

import json

from pymilvus import AsyncMilvusClient

from app.db.milvus import COLLECTION_NAME, VECTOR_FIELD, VECTOR_SIZE
from app.embeddings.embedding_service import embedding_service
from app.retrieval.errors import RetrievalServiceError


async def vector_search(
    client: AsyncMilvusClient | None,
    repo_id: str,
    commit_id: str,
    query: str,
    top_k: int,
) -> list[dict]:
    if client is None:
        raise RetrievalServiceError(503, "Milvus is not configured or unavailable")
    vector = await embedding_service.embed_text(query)
    if vector is None:
        return []
    if len(vector) != VECTOR_SIZE:
        raise RetrievalServiceError(503, "Query embedding has an incompatible vector dimension")
    repo_value = json.dumps(repo_id)
    commit_value = json.dumps(commit_id)
    response = await client.search(
        collection_name=COLLECTION_NAME,
        data=[vector],
        anns_field=VECTOR_FIELD,
        filter=f"repo_id == {repo_value} and commit_id == {commit_value}",
        limit=top_k,
        output_fields=[
            "chunk_id", "repo_id", "commit_id", "file_path", "language", "symbol_name",
            "symbol_type", "parent_symbol", "start_line", "end_line", "content",
        ],
        search_params={"metric_type": "COSINE", "params": {}},
    )
    results = []
    for hit in response[0] if response else []:
        fields = dict(hit.get("entity") or {})
        fields.setdefault("id", hit.get("id"))
        if fields.get("repo_id") != repo_id or fields.get("commit_id") != commit_id:
            continue
        fields["parent_symbol"] = fields.get("parent_symbol") or None
        fields["symbol_name"] = fields.get("symbol_name") or None
        results.append({**fields, "score": float(hit.get("distance", 0.0))})
    return results
