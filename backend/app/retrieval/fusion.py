"""Reciprocal Rank Fusion for independently scored search results."""

from app.config import settings


def reciprocal_rank_fusion(
    result_lists: dict[str, list[dict]],
    rrf_k: int | None = None,
    top_k: int | None = None,
) -> list[dict]:
    constant = settings.RRF_K if rrf_k is None else rrf_k
    if constant < 1:
        raise ValueError("rrf_k must be positive")
    merged: dict[str, dict] = {}
    for source, results in result_lists.items():
        for rank, item in enumerate(results, start=1):
            chunk_id = item.get("chunk_id")
            if not chunk_id:
                continue
            score = float(item.get("score", item.get("retrieval_score", 0.0)))
            entry = merged.setdefault(chunk_id, {
                **item,
                "retrieval_score": 0.0,
                "retrieval_sources": [],
                "source_ranks": {},
                "source_scores": {},
            })
            entry["retrieval_score"] += 1.0 / (constant + rank)
            entry["retrieval_sources"].append(source)
            entry["source_ranks"][source] = rank
            entry["source_scores"][source] = score
    results = sorted(merged.values(), key=lambda item: item["retrieval_score"], reverse=True)
    return results[:top_k] if top_k is not None else results
