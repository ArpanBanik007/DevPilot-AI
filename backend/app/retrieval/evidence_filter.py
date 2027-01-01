"""Validate and safely deduplicate repository evidence before context building."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from app.ingestion.file_filter import contains_sensitive_content


@dataclass(frozen=True)
class EvidenceFilterResult:
    """Validated evidence and content-free reasons for rejected candidates."""

    evidence: tuple[dict[str, Any], ...]
    rejection_counts: dict[str, int]
    integrity_error: bool = False


def _increment(counts: dict[str, int], reason: str, amount: int = 1) -> None:
    counts[reason] = counts.get(reason, 0) + amount


def _valid_source_path(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    if "\\" in value or "\x00" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and all(part not in {".", ".."} for part in path.parts)


def _valid_line(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _evidence_fingerprint(item: dict[str, Any]) -> tuple[object, ...]:
    """Fields that identify one exact source excerpt and citation."""
    return (
        item["repo_id"], item["commit_id"], item["file_path"],
        item["language"], item["symbol_name"], item["symbol_type"],
        item["parent_symbol"], item["start_line"], item["end_line"],
        item["content"],
    )


def _metadata_is_valid(item: dict[str, Any]) -> str | None:
    chunk_id = item.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        return "invalid_chunk_id"
    if not _valid_source_path(item.get("file_path")):
        return "invalid_file_path"
    content = item.get("content")
    if not isinstance(content, str) or not content.strip():
        return "empty_or_invalid_content"
    language = item.get("language")
    symbol_type = item.get("symbol_type")
    if not isinstance(language, str) or not language.strip():
        return "invalid_language"
    if not isinstance(symbol_type, str) or not symbol_type.strip():
        return "invalid_symbol_type"
    if item.get("symbol_name") is not None and not isinstance(item["symbol_name"], str):
        return "invalid_symbol_name"
    if item.get("parent_symbol") is not None and not isinstance(item["parent_symbol"], str):
        return "invalid_parent_symbol"
    start_line = item.get("start_line")
    end_line = item.get("end_line")
    if not _valid_line(start_line) or not _valid_line(end_line):
        return "invalid_line_metadata"
    if start_line < 1 or end_line < start_line:
        return "invalid_line_range"
    return None


def filter_evidence(
    candidates: list[dict[str, Any]],
    repository_id: str,
    commit_id: str,
) -> EvidenceFilterResult:
    """Validate scope, source metadata, and secrets without changing rank order.

    Any candidate with a repository or commit mismatch invalidates the entire
    context. Other invalid candidates are rejected individually. No rejected
    content or scanner exception details are included in the result.
    """
    counts: dict[str, int] = {}
    if not isinstance(repository_id, str) or not repository_id.strip():
        return EvidenceFilterResult((), {"invalid_expected_repository": 1}, True)
    if not isinstance(commit_id, str) or not commit_id.strip():
        return EvidenceFilterResult((), {"invalid_expected_commit": 1}, True)

    scoped: list[dict[str, Any]] = []
    scope_mismatch = False
    for candidate in candidates:
        if not isinstance(candidate, dict):
            _increment(counts, "invalid_candidate")
            continue
        if candidate.get("repo_id") != repository_id:
            _increment(counts, "repository_scope_mismatch")
            scope_mismatch = True
        if candidate.get("commit_id") != commit_id:
            _increment(counts, "commit_scope_mismatch")
            scope_mismatch = True
        scoped.append(candidate)
    if scope_mismatch:
        return EvidenceFilterResult((), counts, True)

    structurally_valid: list[dict[str, Any]] = []
    for candidate in scoped:
        reason = _metadata_is_valid(candidate)
        if reason is not None:
            _increment(counts, reason)
            continue
        try:
            has_secret = contains_sensitive_content(candidate["content"])
            if not isinstance(has_secret, bool):
                raise TypeError("secret scanner returned an invalid result")
        except Exception:
            _increment(counts, "secret_scan_error")
            continue
        if has_secret:
            _increment(counts, "secret_detected")
            continue
        structurally_valid.append(candidate)

    # A single chunk ID must never point at two different source excerpts.
    by_id: dict[str, list[dict[str, Any]]] = {}
    for item in structurally_valid:
        by_id.setdefault(item["chunk_id"], []).append(item)
    conflicting_ids = {
        chunk_id for chunk_id, items in by_id.items()
        if len({_evidence_fingerprint(item) for item in items}) > 1
    }
    for chunk_id in conflicting_ids:
        _increment(counts, "conflicting_chunk_id", len(by_id[chunk_id]))

    unique_ids: set[str] = set()
    unique_evidence: set[tuple[object, ...]] = set()
    kept: list[dict[str, Any]] = []
    for item in structurally_valid:
        chunk_id = item["chunk_id"]
        if chunk_id in conflicting_ids:
            continue
        if chunk_id in unique_ids:
            _increment(counts, "duplicate_chunk_id")
            continue
        fingerprint = _evidence_fingerprint(item)
        if fingerprint in unique_evidence:
            _increment(counts, "duplicate_evidence")
            continue
        unique_ids.add(chunk_id)
        unique_evidence.add(fingerprint)
        kept.append(deepcopy(item))

    return EvidenceFilterResult(tuple(kept), counts)
