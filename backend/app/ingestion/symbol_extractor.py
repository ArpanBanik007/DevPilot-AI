"""Tree-sitter based function/class extraction for supported source files."""

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from threading import local

from tree_sitter_language_pack import Pack


LANGUAGE_BY_EXTENSION = {
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".py": "python",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".go": "go",
}

CLASS_NODE_TYPES = {
    "class_definition", "class_declaration", "class_specifier",
    "struct_specifier", "interface_declaration", "enum_declaration",
    "record_declaration",
}
FUNCTION_NODE_TYPES = {
    "function_definition", "function_declaration", "generator_function_declaration",
    "method_definition", "method_declaration", "constructor_declaration",
    "arrow_function", "lambda_expression", "lambda",
}
METHOD_NODE_TYPES = {
    "method_definition", "method_declaration", "constructor_declaration",
}
DECLARATOR_NAME_TYPES = {"identifier", "field_identifier", "type_identifier"}
WRAPPER_NODE_TYPES = {
    "decorated_definition", "export_statement", "lexical_declaration",
    "variable_declaration", "declaration", "type_declaration",
}

# The language-pack parser wraps a native, thread-affine object. Ingestion calls
# this function via asyncio.to_thread, so each worker thread must create and own
# its own Pack and Parser instances.
_THREAD_PARSERS = local()


def _get_thread_parser(language: str):
    parsers = getattr(_THREAD_PARSERS, "parsers", None)
    if parsers is None:
        parsers = {}
        _THREAD_PARSERS.parsers = parsers
        _THREAD_PARSERS.pack = Pack.new()
    if language not in parsers:
        parsers[language] = _THREAD_PARSERS.pack.parser(language)
    return parsers[language]


@dataclass(frozen=True)
class CodeSymbol:
    name: str
    symbol_type: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    content: str
    parent_symbol: str | None = None


@dataclass(frozen=True)
class SourceSpan:
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    content: str


@dataclass
class SymbolExtraction:
    language: str | None
    symbols: list[CodeSymbol] = field(default_factory=list)
    top_level_spans: list[SourceSpan] = field(default_factory=list)
    parse_error: str | None = None


def language_for_path(file_path: str) -> str | None:
    return LANGUAGE_BY_EXTENSION.get(PurePosixPath(file_path).suffix.lower())


def _line_bounds(node) -> tuple[int, int]:
    start_line = node.start_point.row + 1
    end_line = node.end_point.row + (1 if node.end_point.column > 0 else 0)
    return start_line, max(start_line, end_line)


def _text(source: bytes, node) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8")


def _field_text(source: bytes, node, field_name: str) -> str | None:
    field_node = node.child_by_field_name(field_name)
    return _text(source, field_node).strip() if field_node is not None else None


def _declarator_identifier(source: bytes, node) -> str | None:
    if node is None:
        return None
    if node.type in DECLARATOR_NAME_TYPES and node.child_count == 0:
        return _text(source, node)
    preferred = node.child_by_field_name("declarator")
    if preferred is not None:
        value = _declarator_identifier(source, preferred)
        if value:
            return value
    for child in node.named_children:
        value = _declarator_identifier(source, child)
        if value:
            return value
    return None


def _go_receiver_name(source: bytes, node) -> str | None:
    receiver = node.child_by_field_name("receiver")
    if receiver is None:
        return None
    for child in receiver.named_children:
        type_node = child.child_by_field_name("type")
        if type_node is not None:
            identifiers = [item for item in type_node.named_children if item.type in DECLARATOR_NAME_TYPES]
            if identifiers:
                return _text(source, identifiers[-1]).lstrip("*")
            if type_node.type in DECLARATOR_NAME_TYPES:
                return _text(source, type_node).lstrip("*")
    return None


def _symbol_name(source: bytes, node, line: int) -> str:
    name = _field_text(source, node, "name")
    if name:
        return name

    if node.type == "type_spec":
        name = _field_text(source, node, "name")
        if name:
            return name

    if node.type == "function_definition":
        name = _declarator_identifier(source, node.child_by_field_name("declarator"))
        if name:
            return name

    if node.type == "arrow_function":
        parent = node.parent
        while parent is not None and parent.type in {"variable_declarator", "assignment_expression"}:
            name_node = parent.child_by_field_name("name") or parent.child_by_field_name("left")
            if name_node is not None:
                return _text(source, name_node).strip()
            parent = parent.parent

    return f"anonymous@{line}"


def _expand_wrapper(node):
    expanded = node
    parent = node.parent
    while parent is not None and parent.type in WRAPPER_NODE_TYPES:
        expanded = parent
        parent = parent.parent
    return expanded


def _go_class_name(source: bytes, node) -> str | None:
    if node.type != "type_spec":
        return None
    type_node = node.child_by_field_name("type")
    if type_node is not None and type_node.type in {"struct_type", "interface_type"}:
        return _field_text(source, node, "name")
    return None


def extract_symbols(file_path: str, content: str) -> SymbolExtraction:
    """Parse a source file and extract named functions, methods, and classes.

    Tree-sitter trees with syntax errors are still traversed. A parser/load
    failure is returned as metadata so the chunker can use a line fallback.
    """
    language = language_for_path(file_path)
    result = SymbolExtraction(language=language)
    if language is None:
        result.parse_error = "unsupported language"
        return result
    if not content.strip():
        return result

    source = content.encode("utf-8")
    try:
        parser = _get_thread_parser(language)
        tree = parser.parse(source)
        if tree is None:
            result.parse_error = "parser returned no syntax tree"
            return result
    except Exception as error:
        # Keep error text out of logs and API responses; native parser errors
        # can contain source fragments.
        result.parse_error = f"parser unavailable ({type(error).__name__})"
        return result

    root = tree.root_node

    def walk(node, parent_name: str | None = None, parent_type: str | None = None) -> None:
        node_type = node.type
        symbol_kind: str | None = None
        if node_type in CLASS_NODE_TYPES or _go_class_name(source, node) is not None:
            symbol_kind = "class"
        elif node_type in FUNCTION_NODE_TYPES:
            symbol_kind = "method" if node_type in METHOD_NODE_TYPES or parent_type == "class" else "function"

        current_parent_name = parent_name
        current_parent_type = parent_type
        if symbol_kind:
            start_node = _expand_wrapper(node)
            start_line, end_line = _line_bounds(start_node)
            name = _symbol_name(source, node, start_line)
            symbol_parent = parent_name
            if node_type == "method_declaration" and language == "go":
                symbol_parent = _go_receiver_name(source, node) or parent_name
                symbol_kind = "method"
            symbol = CodeSymbol(
                name=name,
                symbol_type=symbol_kind,
                start_line=start_line,
                end_line=end_line,
                start_byte=start_node.start_byte,
                end_byte=start_node.end_byte,
                content=_text(source, start_node),
                parent_symbol=symbol_parent,
            )
            result.symbols.append(symbol)
            current_parent_name = name
            current_parent_type = symbol_kind

        for child in node.named_children:
            walk(child, current_parent_name, current_parent_type)

    walk(root)

    for child in root.named_children:
        if any(
            symbol.start_byte <= child.start_byte and symbol.end_byte >= child.end_byte
            for symbol in result.symbols
        ):
            continue
        start_line, end_line = _line_bounds(child)
        result.top_level_spans.append(SourceSpan(
            start_line=start_line,
            end_line=end_line,
            start_byte=child.start_byte,
            end_byte=child.end_byte,
            content=_text(source, child),
        ))

    if root.has_error:
        result.parse_error = "syntax errors found"
    return result
