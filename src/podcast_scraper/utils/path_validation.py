"""Path validation and sanitization utilities for security (Issue #379).

This module provides functions to validate and sanitize file paths to prevent
path traversal attacks and ensure cache paths are within designated directories.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=64)
def _realpath_once(absolute: str) -> str:
    return os.path.realpath(absolute)


def resolved_root(root: "str | Path") -> str:
    """``realpath`` of a corpus ROOT, once per process per absolute root.

    A root is fixed for the process, and resolving it on every call was ~10% of the api's CPU
    under load (``realpath`` walks every component with an ``lstat``; Player's sampler,
    2026-12-18). A relative root depends on the working directory and is resolved each time.
    Never for a candidate path under the root: that resolution is the traversal check itself."""
    raw = os.fspath(root)
    if not os.path.isabs(raw):
        return os.path.realpath(raw)
    return _realpath_once(raw)


def normpath_if_under_root(child: str, root: str) -> Optional[str]:
    """Return ``os.path.normpath(child)`` iff it is under *root*; else ``None``.

    This is the sanitizer shape that CodeQL's ``py/path-injection`` recognises:
    ``normpath`` (or ``realpath``) followed by ``startswith`` on the same variable.
    Callers should use the returned string for all subsequent FS access.
    """
    try:
        normed = os.path.normpath(child)
        root_normed = os.path.normpath(root)
    except (OSError, ValueError):
        return None
    safe_prefix = root_normed + os.sep
    if normed == root_normed or normed.startswith(safe_prefix):
        return normed
    return None


def validate_cache_path(path: str | Path, base_dir: Optional[str | Path] = None) -> Path:
    """Validate and sanitize cache path to prevent path traversal.

    Args:
        path: Cache path to validate
        base_dir: Base directory that cache must be within (optional)

    Returns:
        Resolved, validated Path object

    Raises:
        ValueError: If path is invalid or outside base_dir
    """
    path_obj = Path(path).resolve()

    # Check for path traversal attempts
    if ".." in str(path):
        raise ValueError(
            f"Invalid cache path: '{path}' contains '..' (path traversal attempt). "
            "Cache paths must be absolute or relative to base directory."
        )

    # If base_dir is provided, ensure path is within it
    if base_dir:
        base_path = Path(base_dir).resolve()
        try:
            # Check if path is within base_dir
            path_obj.relative_to(base_path)
        except ValueError:
            raise ValueError(
                f"Cache path '{path}' is outside base directory '{base_dir}'. "
                "This prevents path traversal attacks."
            )

    return path_obj


def sanitize_model_name(model_name: str) -> str:
    """Sanitize model name to prevent path injection.

    Args:
        model_name: Model identifier (e.g., "facebook/bart-base")

    Returns:
        Sanitized model name

    Raises:
        ValueError: If model name contains invalid characters
    """
    # Model names should only contain alphanumeric, dash, underscore, and slash
    import re

    if not re.match(r"^[a-zA-Z0-9_\-/]+$", model_name):
        raise ValueError(
            f"Invalid model name: '{model_name}'. "
            "Model names must only contain alphanumeric characters, "
            "dashes, underscores, and slashes."
        )

    # Prevent path traversal in model names
    if ".." in model_name or model_name.startswith("/"):
        raise ValueError(
            f"Invalid model name: '{model_name}'. "
            "Model names cannot contain '..' or start with '/'."
        )

    return model_name


def validate_path_is_safe(
    path: str,
    trusted_roots: list[Path],
    allow_absolute: bool = False,
) -> bool:
    """Validate that a path is within trusted root directories.

    Args:
        path: Path to validate
        trusted_roots: List of trusted root directories
        allow_absolute: If True, allow absolute paths outside trusted roots
                        (with warning). If False, only allow paths within
                        trusted roots.

    Returns:
        True if path is safe, False otherwise
    """
    try:
        path_obj = Path(path).resolve()
    except (OSError, RuntimeError):
        return False

    # Check if path is within any trusted root
    for root in trusted_roots:
        try:
            path_obj.relative_to(root)
            return True
        except ValueError:
            # Path is not relative to this root, try next
            continue

    # If allow_absolute is True, allow absolute paths (but they're not "safe")
    if allow_absolute and path_obj.is_absolute():
        return True

    return False


def safe_resolve_directory(path: Path) -> Optional[Path]:
    """Resolve a directory path for local corpus use; reject traversal and null bytes.

    Returns a ``realpath``-resolved ``Path`` or ``None``.  ``realpath`` is
    recognised by CodeQL as a path normaliser (same as ``normpath``).
    """
    raw = str(path)
    if "\x00" in raw:
        return None
    if ".." in raw.split(os.sep):
        return None
    try:
        expanded = os.path.expanduser(raw)
    except (OSError, RuntimeError):
        return None
    if "\x00" in expanded:
        return None
    normed = os.path.normpath(expanded)
    if ".." in normed.split(os.sep):
        return None
    try:
        resolved = os.path.realpath(normed)
    except (OSError, RuntimeError):
        return None
    return Path(resolved)


def is_resolved_path_under_root(candidate: Path, root: Path) -> bool:
    """Return True if *candidate* is under *root* (``normpath`` + ``startswith`` guard)."""
    return normpath_if_under_root(str(candidate), str(root)) is not None


def resolves_under_root(candidate: "str | Path", root: "str | Path") -> bool:
    """True if ``candidate`` resolves (FOLLOWING symlinks) to inside ``root``.

    Stronger than :func:`is_resolved_path_under_root` / ``normpath_if_under_root``
    (both string-level): catches a symlink *inside* the tree that points outside
    it. Use before serving a file that ``FileResponse`` would follow (review
    2026-07-17 — corpus_binary / corpus_text_file symlink-escape gap).
    """
    real = os.path.realpath(str(candidate))
    root_real = resolved_root(root)
    return real == root_real or real.startswith(root_real + os.sep)


def safe_relpath_under_corpus_root(root: Path, relative: str) -> Optional[str]:
    """Join *relative* under resolved *root*; return normpath string only if under *root*.

    Rejects absolute paths, empty paths, and ``..`` segments. Recognised by CodeQL
    ``py/path-injection`` when the returned string is passed to ``open`` / ``os.path.*``.
    """
    root_s = os.path.normpath(resolved_root(root))
    rel = relative.strip().replace("\\", "/").lstrip("/")
    if not rel:
        return None
    parts = [p for p in rel.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        return None
    joined = os.path.normpath(os.path.join(root_s, *parts))
    return normpath_if_under_root(joined, root_s)


def safe_fixed_file_under_root(root: Path, filename: str) -> Optional[str]:
    """Single path segment (e.g. ``corpus_manifest.json``) under *root*."""
    fn = filename.strip()
    if not fn or "/" in fn or "\\" in fn or ".." in fn:
        return None
    root_s = os.path.normpath(resolved_root(root))
    joined = os.path.normpath(os.path.join(root_s, fn))
    return normpath_if_under_root(joined, root_s)
