"""Corpus-completeness gate: the corpus's checks and the served index's staleness (#1494 / #1497).

A read-only guard that catches a corpus which would silently under-serve the MCP / player /
search surfaces if deployed:

- **Index staleness (#1494).** The served LanceDB index schema is older than the code's
  ``LANCE_SCHEMA_VERSION`` → every semantic search returns ``no_index`` (a FAISS-v1 index sat on
  v3 code for months, silently dead). ``assess_index_staleness`` is positive-evidence based, like
  the read path's own ``lance_index_is_stale``.
- **Edge / stage completeness (#1497).** The corpus is missing the typed edges / enrichments /
  diarization the current relational-query layer traverses → ~16 MCP tools return empty. The
  checks are ``db check-corpus``'s ``present_`` checks, which state those stages as rows.

:func:`check_corpus` is those checks plus the index staleness, as the index is still a file built
from the rows. The CLI (``corpus-completeness-check``) / ``make corpus-completeness-check`` turn a
failure into a non-zero exit so a deploy can gate on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from .search.backends.lancedb_backend import LANCE_SCHEMA_VERSION, stored_schema_version
from .search.hybrid_search import lance_index_dir
from .utils.path_validation import safe_resolve_directory


@dataclass
class IndexStaleness:
    """Served LanceDB index schema vs the code's ``LANCE_SCHEMA_VERSION`` (#1494)."""

    present: bool
    served_version: Optional[int]
    code_version: int
    stale: bool

    @property
    def ok(self) -> bool:
        # A servable index must exist AND match (or exceed) the code schema.
        return self.present and not self.stale

    def reason(self) -> str:
        """Human-readable explanation of the index staleness verdict."""
        if not self.present:
            return "no LanceDB index (search/lance_index) — every semantic search returns no_index"
        if self.stale:
            return (
                f"index schema v{self.served_version} < code v{self.code_version} "
                "— stale; read path reports no_index (reindex: make index-two-tier)"
            )
        return f"index schema v{self.served_version} matches code v{self.code_version}"


def assess_index_staleness(corpus_root: Path) -> IndexStaleness:
    """Compare the on-disk LanceDB index schema version against the code's expected version."""
    index_dir = lance_index_dir(corpus_root)
    served = stored_schema_version(index_dir)
    stale = served is not None and served < LANCE_SCHEMA_VERSION
    return IndexStaleness(
        present=served is not None,
        served_version=served,
        code_version=LANCE_SCHEMA_VERSION,
        stale=stale,
    )


def check_corpus(corpus_root: Path) -> Tuple[bool, str]:
    """(ok, formatted report): the index's staleness and every ``db check-corpus`` check. ``ok`` is
    the gate's verdict."""
    from podcast_scraper.db import corpus_checks

    resolved = safe_resolve_directory(corpus_root)
    index = assess_index_staleness(Path(resolved) if resolved is not None else Path(corpus_root))
    results = corpus_checks.run_on_corpus_db(corpus_checks.CHECKS)
    lines = [f"index: {index.reason()}"]
    for r in results:
        lines.append(
            f"PASS {r.name}"
            if r.passed
            else f"FAIL {r.name}: {r.count} e.g. {', '.join(r.examples)}"
        )
    ok = index.ok and all(r.passed for r in results)
    lines.append(f"VERDICT: {'PASS' if ok else 'FAIL'}")
    return ok, "\n".join(lines)
