"""An item's ``has_gi``, ``has_kg`` and ``has_moments`` flags, from its files (CRFC-005 §3.2).

The flags are the ones today's card shows, computed by the same functions: the catalog row
(``corpus_catalog.catalog_row_for_metadata_path``) for ``has_gi`` and ``has_kg``, and
``app_moments.has_moments`` over the episode's GI file for ``has_moments``. They are the item
row's own columns; the
``item_cards`` table that copied them is gone (corpus_0027), so a list reads the item.

A podcast episode only, in this slice; an episode the catalog does not show (unusable, D-44) has
no flags: its columns are cleared.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from podcast_scraper.grounded_insights_view import gi_read_view
from podcast_scraper.server.app_moments import has_moments
from podcast_scraper.server.corpus_catalog import catalog_row_for_metadata_path
from podcast_scraper.utils.path_validation import safe_relpath_under_corpus_root

#: The ``content_items`` flags read from the item's files. ``has_transcript`` is not one: it says
#: whether a transcript document exists (``corpus_writer.mark_has_transcript``).
FLAGS = ("has_gi", "has_kg", "has_moments")


def _has_moments(corpus_root: Path, row: Any) -> bool:
    """:func:`~podcast_scraper.server.app_moments.has_moments` of the episode's GI file, which
    is the import's input; ``False`` with no readable GI file."""
    if not row.has_gi or not row.gi_relative_path:
        return False
    safe = safe_relpath_under_corpus_root(corpus_root, row.gi_relative_path)
    if not safe:
        return False
    try:
        gi = json.loads((Path(corpus_root) / safe).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(gi, dict) and has_moments(gi_read_view(gi))


def item_flags(corpus_root: Path, metadata_relpath: str) -> Optional[dict[str, bool]]:
    """The :data:`FLAGS` of the episode at ``metadata_relpath``, or ``None`` when the catalog shows
    no row for it."""
    row = catalog_row_for_metadata_path(corpus_root, metadata_relpath)
    if row is None:
        return None
    return {
        "has_gi": row.has_gi,
        "has_kg": row.has_kg,
        "has_moments": _has_moments(corpus_root, row),
    }
