"""Create line-addressable semantic chunks from source and documentation."""

import re
import os
from dataclasses import dataclass

from app.ingestion.symbol_extractor import CodeSymbol, SymbolExtraction


MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+\S.*$", re.MULTILINE)
DEFAULT_CHUNK_MAX_LINES = 80
DEFAULT_CHUNK_OVERLAP_LINES = 8
FALLBACK_LANGUAGE_BY_EXTENSION = {
    ".html": "html", ".css": "css", ".scss": "scss", ".json": "json",
    ".sql": "sql", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".md": "markdown", ".markdown": "markdown", ".mdx": "markdown",
}


def resolve_file_language(file_path: str, parsed_language: str | None = None) -> str:
    """Keep useful language metadata even when a grammar is unavailable."""
    if parsed_language:
        return parsed_language
    return FALLBACK_LANGUAGE_BY_EXTENSION.get(os.path.splitext(file_path)[1].lower(), "text")


def get_chunk_settings() -> tuple[int, int]:
    """Read safe line-size settings from the backend environment."""
    try:
        max_lines = int(os.getenv("REPOSITORY_CHUNK_MAX_LINES", str(DEFAULT_CHUNK_MAX_LINES)))
        overlap_lines = int(os.getenv("REPOSITORY_CHUNK_OVERLAP_LINES", str(DEFAULT_CHUNK_OVERLAP_LINES)))
        if max_lines < 1 or overlap_lines < 0 or overlap_lines >= max_lines:
            raise ValueError("invalid chunk limits")
        return max_lines, overlap_lines
    except ValueError:
        return DEFAULT_CHUNK_MAX_LINES, DEFAULT_CHUNK_OVERLAP_LINES


@dataclass(frozen=True)
class ChunkDraft:
    content: str
    start_line: int
    end_line: int
    language: str
    symbol_name: str | None = None
    symbol_type: str = "module"
    parent_symbol: str | None = None


def _line_slice(lines: list[str], start_line: int, end_line: int) -> str:
    return "\n".join(lines[max(0, start_line - 1):end_line])


def _split_range(
    lines: list[str],
    start_line: int,
    end_line: int,
    max_lines: int,
    overlap_lines: int,
    language: str,
    symbol_name: str | None = None,
    symbol_type: str = "module",
    parent_symbol: str | None = None,
) -> list[ChunkDraft]:
    if start_line > end_line:
        return []
    step = max_lines - overlap_lines
    chunks: list[ChunkDraft] = []
    current = start_line
    while current <= end_line:
        last = min(current + max_lines - 1, end_line)
        text = _line_slice(lines, current, last)
        if text.strip():
            chunks.append(ChunkDraft(
                content=text,
                start_line=current,
                end_line=last,
                language=language,
                symbol_name=symbol_name,
                symbol_type=symbol_type,
                parent_symbol=parent_symbol,
            ))
        if last == end_line:
            break
        current += step
    return chunks


def _emit_symbol(
    lines: list[str],
    symbol: CodeSymbol,
    max_lines: int,
    overlap_lines: int,
    language: str,
) -> list[ChunkDraft]:
    return _split_range(
        lines,
        symbol.start_line,
        symbol.end_line,
        max_lines,
        overlap_lines,
        language,
        symbol_name=symbol.name,
        symbol_type=symbol.symbol_type,
        parent_symbol=symbol.parent_symbol,
    )


def _top_level_groups(extraction: SymbolExtraction, max_lines: int) -> list[tuple[int, int]]:
    spans = sorted(extraction.top_level_spans, key=lambda span: (span.start_line, span.end_line))
    groups: list[tuple[int, int]] = []
    for span in spans:
        if not groups:
            groups.append((span.start_line, span.end_line))
            continue
        start, end = groups[-1]
        next_end = max(end, span.end_line)
        if span.start_line <= end + 1 and next_end - start + 1 <= max_lines:
            groups[-1] = (start, next_end)
        else:
            groups.append((span.start_line, span.end_line))
    return groups


def _markdown_chunks(
    lines: list[str],
    max_lines: int,
    overlap_lines: int,
) -> list[ChunkDraft]:
    full_text = "\n".join(lines)
    heading_matches = list(MARKDOWN_HEADING.finditer(full_text))
    if not heading_matches:
        return _split_range(lines, 1, len(lines), max_lines, overlap_lines, "markdown")

    sections: list[tuple[int, int, str | None]] = []
    first_heading_line = full_text[:heading_matches[0].start()].count("\n") + 1
    if first_heading_line > 1 and any(line.strip() for line in lines[:first_heading_line - 1]):
        sections.append((1, first_heading_line - 1, None))
    for index, heading in enumerate(heading_matches):
        start = full_text[:heading.start()].count("\n") + 1
        if index + 1 < len(heading_matches):
            end = full_text[:heading_matches[index + 1].start()].count("\n")
        else:
            end = len(lines)
        heading_text = heading.group(0).lstrip("# ").strip()
        sections.append((start, end, heading_text or None))

    chunks: list[ChunkDraft] = []
    for start, end, name in sections:
        chunks.extend(_split_range(
            lines, start, end, max_lines, overlap_lines, "markdown",
            symbol_name=name, symbol_type="markdown_section" if name else "module",
        ))
    return chunks


def chunk_file(
    file_path: str,
    content: str,
    extraction: SymbolExtraction,
    max_lines: int = DEFAULT_CHUNK_MAX_LINES,
    overlap_lines: int = DEFAULT_CHUNK_OVERLAP_LINES,
) -> list[ChunkDraft]:
    """Chunk a file while retaining source line ranges and nonempty content."""
    if max_lines < 1 or overlap_lines < 0 or overlap_lines >= max_lines:
        raise ValueError("max_lines must be positive and overlap_lines must be smaller than max_lines")
    if not content.strip():
        return []

    lines = content.splitlines()
    language = resolve_file_language(file_path, extraction.language)
    if file_path.lower().endswith((".md", ".markdown", ".mdx")):
        drafts = _markdown_chunks(lines, max_lines, overlap_lines)
    elif extraction.parse_error:
        drafts = _split_range(lines, 1, len(lines), max_lines, overlap_lines, language)
    elif not extraction.symbols and not extraction.top_level_spans:
        drafts = _split_range(lines, 1, len(lines), max_lines, overlap_lines, language)
    else:
        drafts = []
        classes = sorted(
            (symbol for symbol in extraction.symbols if symbol.symbol_type == "class"),
            key=lambda symbol: (symbol.start_line, -symbol.end_line),
        )
        class_ranges = [(symbol.start_line, symbol.end_line) for symbol in classes]
        processed_symbols: set[tuple[str, int, int]] = set()

        for class_symbol in classes:
            class_length = class_symbol.end_line - class_symbol.start_line + 1
            methods = sorted((
                symbol for symbol in extraction.symbols
                if symbol.symbol_type == "method"
                and symbol.parent_symbol == class_symbol.name
                and symbol.start_line >= class_symbol.start_line
                and symbol.end_line <= class_symbol.end_line
            ), key=lambda symbol: (symbol.start_line, symbol.end_line))

            if class_length <= max_lines or not methods:
                drafts.extend(_emit_symbol(lines, class_symbol, max_lines, overlap_lines, language))
                processed_symbols.add((class_symbol.name, class_symbol.start_line, class_symbol.end_line))
                continue

            cursor = class_symbol.start_line
            for method in methods:
                if method.start_line > cursor:
                    drafts.extend(_split_range(
                        lines, cursor, method.start_line - 1, max_lines, overlap_lines,
                        language, class_symbol.name, "class", class_symbol.parent_symbol,
                    ))
                drafts.extend(_emit_symbol(lines, method, max_lines, overlap_lines, language))
                processed_symbols.add((method.name, method.start_line, method.end_line))
                cursor = max(cursor, method.end_line + 1)
            if cursor <= class_symbol.end_line:
                drafts.extend(_split_range(
                    lines, cursor, class_symbol.end_line, max_lines, overlap_lines,
                    language, class_symbol.name, "class", class_symbol.parent_symbol,
                ))
            processed_symbols.add((class_symbol.name, class_symbol.start_line, class_symbol.end_line))

        for symbol in extraction.symbols:
            key = (symbol.name, symbol.start_line, symbol.end_line)
            if symbol.symbol_type == "class" or key in processed_symbols:
                continue
            if any(start <= symbol.start_line and symbol.end_line <= end for start, end in class_ranges):
                continue
            drafts.extend(_emit_symbol(lines, symbol, max_lines, overlap_lines, language))

        for start, end in _top_level_groups(extraction, max_lines):
            if any(class_start <= start and end <= class_end for class_start, class_end in class_ranges):
                continue
            drafts.extend(_split_range(
                lines, start, end, max_lines, overlap_lines, language,
                symbol_type="module",
            ))

    unique: list[ChunkDraft] = []
    seen: set[tuple[str, int, int, str | None, str]] = set()
    for draft in drafts:
        key = (draft.content, draft.start_line, draft.end_line, draft.symbol_name, draft.symbol_type)
        if draft.content.strip() and key not in seen:
            seen.add(key)
            unique.append(draft)
    return unique
