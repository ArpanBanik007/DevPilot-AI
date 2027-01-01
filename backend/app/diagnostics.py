"""Safe exception diagnostics that exclude messages, locals, and request data."""

from __future__ import annotations

from pathlib import PurePath
import traceback


def safe_exception_traceback(error: BaseException, limit: int = 12) -> str:
    """Return traceback locations only, never source lines, locals, or values."""
    frames = traceback.extract_tb(error.__traceback__, limit=limit)
    if not frames:
        return "no_traceback"
    return " > ".join(
        f"{PurePath(frame.filename).name}:{frame.name}:{frame.lineno}"
        for frame in frames
    )
