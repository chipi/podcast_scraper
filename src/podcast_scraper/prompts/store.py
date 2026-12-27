"""Lightweight prompt management for LLM experiments and production use.

Features:
- File-based prompts (Jinja2 templates)
- Loading by logical name (e.g. "openai/summarization/bullets_json_v1")
- In-memory caching to avoid repeated disk I/O
- Optional templating parameters via Jinja2
- SHA256 hashes for reproducible experiment metadata

This module implements versioned prompt management and loading.

Prompt directory structure:
  prompts/
    shared/summarization/  # Cross-provider templates (e.g. JSON bullet summaries)
    openai/                # OpenAI-specific prompts
    anthropic/             # Anthropic-specific prompts
    ...

Summarization templates under ``<provider>/summarization/<name>.j2`` that are missing on
disk fall back to ``shared/summarization/<name>.j2`` so every LLM provider can use the same
bullet/JSON prompts without duplicating files. See ``docs/guides/PREPROCESSING_PROFILES_GUIDE.md``,
``prompts/shared/README.md``, and ``config.py`` (prompt_store fields).
"""

from __future__ import annotations

import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from jinja2 import Template

# Root directory where all your prompt templates live.
# Default: prompts/ (shared root, with provider subdirectories: openai/, anthropic/, etc.)
# Can be overridden via environment variable PROMPT_DIR
_PROMPT_DIR = Path(__file__).resolve().parent


class PromptNotFoundError(FileNotFoundError):
    """Raised when a requested prompt template is not found on disk."""


def set_prompt_dir(path: str | Path) -> None:
    """Set the root directory for prompt templates.

    Useful for testing or custom prompt locations.

    Args:
        path: Path to prompt directory
    """
    global _PROMPT_DIR
    _PROMPT_DIR = Path(path).resolve()
    # Clear cache when directory changes
    _load_template.cache_clear()


def get_prompt_dir() -> Path:
    """Get the current prompt directory.

    Returns:
        Path to prompt directory
    """
    return _PROMPT_DIR


def _active_prompt_dir() -> Path:
    env_prompt_dir = os.getenv("PROMPT_DIR")
    if env_prompt_dir:
        return Path(env_prompt_dir).resolve()
    return _PROMPT_DIR


def _rel_path_for_name(name: str) -> Path:
    if name.endswith(".j2"):
        return Path(name)
    return Path(name + ".j2")


def _resolve_template_path(prompt_dir: Path, rel_path: Path) -> Path:
    """Resolve template path, with shared summarization fallback."""
    # Containment guard (review low/prompt-store): the prompt-version name is
    # config-driven, so reject any ``..`` traversal before touching the fs.
    if ".." in rel_path.parts:
        raise ValueError(f"prompt template name escapes the prompt dir: {rel_path}")
    primary = prompt_dir / rel_path
    if primary.is_file():
        return primary
    parts = rel_path.parts
    if len(parts) >= 2 and parts[-2] == "summarization":
        shared = prompt_dir / Path("shared") / "summarization" / rel_path.name
        if shared.is_file():
            return shared
    return primary


def _search_dirs() -> List[Path]:
    """Installed extensions' prompt directories, in load order, then this package's."""
    from ..extensions import load_extensions

    dirs: List[Path] = []
    for ext in load_extensions():
        dirs.extend(Path(d).resolve() for d in ext.prompt_dirs())
    dirs.append(_active_prompt_dir())
    return dirs


def _find_template(rel_path: Path) -> Tuple[Path, Path]:
    """``(template path, the directory it was found in)``.

    The exact name is looked for in every directory first (extensions', then this package's), and
    only then the shared summarization fallback, in the same order. So a provider's own template
    in this package is still preferred to an extension's shared one. Not found: the first
    directory's exact path, which does not exist.
    """
    if ".." in rel_path.parts:
        raise ValueError(f"prompt template name escapes the prompt dir: {rel_path}")
    dirs = _search_dirs()
    for d in dirs:
        if (d / rel_path).is_file():
            return d / rel_path, d
    for d in dirs:
        path = _resolve_template_path(d, rel_path)
        if path.is_file():
            return path, d
    return dirs[0] / rel_path, dirs[0]


def template_exists(name: str) -> bool:
    """True when ``name`` (without ``.j2``) is a template in an extension's directory or this
    package's, by its exact name: the shared summarization fallback does not count."""
    rel_path = Path(f"{name}.j2")
    if ".." in rel_path.parts:
        raise ValueError(f"prompt template name escapes the prompt dir: {rel_path}")
    return any((d / rel_path).is_file() for d in _search_dirs())


def _template_path_or_raise(rel_path: Path, requested_name: str) -> Tuple[Path, Path]:
    path, base = _find_template(rel_path)
    if not path.is_file():
        searched = ", ".join(str(d) for d in _search_dirs())
        raise PromptNotFoundError(
            f"Prompt template not found: {path}\n"
            f"  Searched in: {searched}\n"
            f"  Requested name: {requested_name}"
        )
    return path, base


@lru_cache(maxsize=None)
def _load_template(name: str) -> Template:
    """
    Load and cache a Jinja2 template by logical name.

    Example:
        name="openai/summarization/bundled_clean_summary_user_v1"
            -> prompts/openai/summarization/bundled_clean_summary_user_v1.j2

    Args:
        name: Logical name without .j2 extension

    Returns:
        Jinja2 Template object

    Raises:
        PromptNotFoundError: If template file doesn't exist
    """
    rel_path = _rel_path_for_name(name)
    path, _ = _template_path_or_raise(rel_path, name)
    text = path.read_text(encoding="utf-8")
    # Explicit annotation: mypy 2.3.0's jinja2 stubs infer Template(...) as Any, which
    # trips no-any-return on the declared -> Template signature.
    template: Template = Template(text)
    return template


def _profiled(name: str, profile: Optional[str]) -> str:
    """``<profile>/<name>`` when a content type's prompt profile has its own template of that
    exact name (Common #220), else ``name``. No profile: ``name``, today's lookup."""
    if not profile:
        return name
    override = f"{profile}/{name}"
    return override if template_exists(override) else name


def render_prompt(name: str, profile: Optional[str] = None, /, **params: Any) -> str:
    """
    Render a prompt template with optional parameters.

    Args:
        name: Logical name, e.g. "openai/summarization/bullets_json_v1"
        profile: A content type's ``prompt_profile``: ``<profile>/<name>`` is used where it
            exists, else ``name``. Positional only: the template parameters come from config
            (``summary_prompt_params``), so a ``profile=`` keyword stays a template parameter.
        **params: Template parameters passed to Jinja2 .render()

    Returns:
        Rendered prompt string (stripped of leading/trailing whitespace).

    Example:
        >>> render_prompt("openai/summarization/bullets_json_v1", transcript="...")
        "Summarize the following podcast episode transcript..."

    Raises:
        PromptNotFoundError: If template file doesn't exist
    """
    tmpl = _load_template(_profiled(name, profile))
    return tmpl.render(**params).strip()


def get_prompt_source(name: str, *, profile: Optional[str] = None) -> str:
    """
    Return the raw template source text (without rendering).
    Useful for hashing / metadata.

    Args:
        name: Logical name, e.g. "openai/summarization/bullets_json_v1"
        profile: As :func:`render_prompt`'s

    Returns:
        Raw template source as string

    Raises:
        PromptNotFoundError: If template file doesn't exist
    """
    name = _profiled(name, profile)
    rel_path = _rel_path_for_name(name)
    path, _ = _template_path_or_raise(rel_path, name)
    return path.read_text(encoding="utf-8")


def hash_text(text: str) -> str:
    """
    Return a SHA256 hex digest for arbitrary text.

    Args:
        text: Text to hash

    Returns:
        SHA256 hash as hex string
    """
    return sha256(text.encode("utf-8")).hexdigest()


def get_prompt_metadata(
    name: str,
    params: Dict[str, Any] | None = None,
    *,
    profile: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Return metadata describing a prompt configuration.

    Includes:
        - logical name ("openai/summarization/bullets_json_v1")
        - filename (relative path)
        - sha256 hash of template source
        - params used for rendering (if any)

    Args:
        name: Logical name, e.g. "openai/summarization/bullets_json_v1"
        params: Optional template parameters
        profile: As :func:`render_prompt`'s: the metadata names and hashes the template used

    Returns:
        Dictionary with prompt metadata

    Raises:
        PromptNotFoundError: If template file doesn't exist
    """
    name = _profiled(name, profile)
    rel_path = _rel_path_for_name(name)
    path, base = _template_path_or_raise(rel_path, name)
    source = path.read_text(encoding="utf-8")

    metadata: Dict[str, Any] = {
        "name": name,
        "file": str(path.relative_to(base)),
        "sha256": hash_text(source),
    }

    if params:
        metadata["params"] = params

    return metadata


def clear_cache() -> None:
    """Clear the prompt template cache.

    Useful for testing or when prompts are updated during development.
    """
    _load_template.cache_clear()
