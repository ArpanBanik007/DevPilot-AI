"""Path and content checks applied before repository files leave the loader."""

import os
import re
from pathlib import PurePosixPath


ALLOWED_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".scss",
    ".json", ".md", ".mdx", ".yaml", ".yml", ".toml", ".sql", ".java",
    ".c", ".h", ".cc", ".cpp", ".cxx", ".hh", ".hpp", ".hxx", ".go",
}

EXCLUDED_DIRECTORIES = {
    ".git", "node_modules", ".next", "dist", "build", "venv", ".venv",
    "__pycache__", "coverage", ".cache", "vendor",
}

EXCLUDED_FILENAMES = {
    "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml",
    "poetry.lock", "uv.lock", "pdm.lock", "cargo.lock", "composer.lock",
    "gemfile.lock", "go.sum", "credentials.json", "secrets.json",
    "id_rsa", "id_ed25519",
    ".npmrc", ".pypirc", ".netrc", ".dockercfg", ".dockerconfigjson",
    "auth.json", "token.json", "passwords.json", "service-account.json",
    "serviceaccount.json",
}

SENSITIVE_NAME = re.compile(
    r"(^|[._-])(secret|secrets|credential|credentials|private[-_]?key|api[-_]?key)([._-]|$)",
    re.IGNORECASE,
)
SENSITIVE_CONFIG_NAME = re.compile(
    r"(?:^|[._-])(?:token|tokens|password|passwd|auth)(?:[._-](?:local|prod|production|secret|secrets))?\.(?:json|ya?ml|toml|ini|cfg)$",
    re.IGNORECASE,
)
GENERATED_NAME = re.compile(
    r"(?:\.generated\.|\.gen\.|_generated\.|\.g\.(?:js|jsx|ts|tsx)$|_pb2(?:_grpc)?\.py$)",
    re.IGNORECASE,
)

SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(
        r"(?i)(?:^|[^A-Za-z0-9])(?:[A-Za-z0-9]+[_-])*(?:api[_-]?key|"
        r"client[_-]?secret|password|passwd|secret[_-]?(?:access[_-]?)?key|"
        r"access[_-]?key|access[_-]?token|auth[_-]?token|token)\s*[:=]\s*"
        r"['\"]?([A-Za-z0-9/+_=-]{12,})"
    ),
)

_DEFAULT_MAX_FILE_SIZE_BYTES = 512 * 1024
_BINARY_EXTENSIONS = {
    ".7z", ".a", ".avi", ".bin", ".class", ".dll", ".dylib", ".exe",
    ".gif", ".gz", ".ico", ".jar", ".jpeg", ".jpg", ".mp3", ".mp4",
    ".o", ".pdf", ".png", ".pyc", ".so", ".sqlite", ".tar", ".wasm",
    ".webp", ".woff", ".woff2", ".zip",
}


def get_max_file_size_bytes() -> int:
    raw_value = os.getenv("REPOSITORY_MAX_FILE_SIZE_BYTES")
    if raw_value is None:
        return _DEFAULT_MAX_FILE_SIZE_BYTES
    try:
        value = int(raw_value)
    except ValueError:
        return _DEFAULT_MAX_FILE_SIZE_BYTES
    return value if value > 0 else _DEFAULT_MAX_FILE_SIZE_BYTES


def _safe_path_parts(path: str) -> tuple[str, ...] | None:
    if not path or "\\" in path or "\x00" in path:
        return None
    candidate = PurePosixPath(path)
    if candidate.is_absolute() or any(part in {".", ".."} for part in candidate.parts):
        return None
    return candidate.parts


def file_exclusion_reason(path: str, size: int, max_file_size: int | None = None) -> str | None:
    """Return a stable, content-free reason when a path should be excluded."""
    parts = _safe_path_parts(path)
    if parts is None or not parts or size < 0:
        return "unsafe_path_or_size"

    if any(part.lower() in EXCLUDED_DIRECTORIES for part in parts[:-1]):
        return "excluded_directory"

    filename = parts[-1]
    lowered_name = filename.lower()
    suffix = PurePosixPath(filename).suffix.lower()
    limit = max_file_size if max_file_size is not None else get_max_file_size_bytes()

    if lowered_name.startswith(".env") or lowered_name in EXCLUDED_FILENAMES:
        return "sensitive_or_dependency_filename"
    if SENSITIVE_NAME.search(filename) or SENSITIVE_CONFIG_NAME.search(filename):
        return "sensitive_filename"
    if size > limit:
        return "file_size_limit"
    if suffix not in ALLOWED_EXTENSIONS:
        return "unsupported_extension"
    if suffix in _BINARY_EXTENSIONS:
        return "binary_extension"
    if lowered_name.endswith((".min.js", ".min.css", ".map")):
        return "generated_or_minified_file"
    if GENERATED_NAME.search(lowered_name):
        return "generated_or_minified_file"

    return None


def should_include_file(path: str, size: int, max_file_size: int | None = None) -> bool:
    """Return whether a repository path is safe and useful to fetch."""
    return file_exclusion_reason(path, size, max_file_size) is None


def is_binary_content(content: bytes) -> bool:
    """Reject NUL bytes and content that cannot be decoded as UTF-8."""
    if b"\x00" in content:
        return True
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return any(ord(character) < 32 and character not in "\t\n\r\f" for character in text)


def contains_sensitive_content(content: str) -> bool:
    """Conservatively reject common credential formats and assignments."""
    return any(pattern.search(content) for pattern in SECRET_PATTERNS)
