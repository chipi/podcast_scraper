"""Served from rows, a transcript named by its corpus path (``GET /api/corpus/text-file``).

The rows keep no file path. Episode detail hands out ``feeds/<feed>/<run>/transcripts/<stem>.txt``,
the stem being the metadata file's (the importer's own default, ``corpus_items._transcripts_of``),
and this module reads such a path back as an identifier: the metadata path names the item, the
file name the variant. An episode whose metadata names another transcript path gets this one
instead, and the same document (database, 2026-11-30; 312 of the 4,150 podcast metadata files of
snapshot-prod-20261129 name another).

- ``<stem>.txt``: the English render, else the body in the episode's own language (as the files
  are tried); ``<stem>.<lang>.txt`` the own-language body; ``.adfree.txt`` and ``.cleaned.txt``
  their variants. The body is the document's segments joined, byte for byte the file's; with
  ``shown`` its turn labels are written as the speakers are shown
  (``db.transcript_segments.shown_body``), for a reader that uses no offsets.
- the same names with ``.segments.json`` for ``.txt``: the segment entries
  (``db.transcript_segments.raw_segments``).
- anything else (``.md``, ``.vtt``, ``.srt``, another ``.json``, a news file): not found.

A stem can itself end in what reads as a language (``.ai``, ``.com``): it is the sanitized title,
which keeps dots, followed by the run suffix only when the run has one
(``utils.filesystem.build_whisper_output_name``). So the whole name is tried as the stem first,
and a trailing ``.<lang>`` is read as the language only when the whole name names no item (review
item 9; snapshot-prod-20261129 has no such stem among 4,150, and no ``.<lang>.txt`` file among
14,577 transcripts).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.corpus_catalog import CatalogEpisodeRow

_TRANSCRIPT_PATH = re.compile(r"^(feeds/[^/]+/[^/]+)/transcripts/([^/]+)$")
_LANG = re.compile(r"\.[a-z]{2,3}$")
_SEGMENTS = ".segments.json"
_TEXT = ".txt"
_METADATA = ".metadata.json"


def derived_transcript_relpath(metadata_relpath: str) -> Optional[str]:
    """``feeds/<feed>/<run>/transcripts/<stem>.txt`` for ``.../metadata/<stem>.metadata.json``."""
    run, _, name = metadata_relpath.rpartition("/metadata/")
    if not run.startswith("feeds/") or not name.endswith(_METADATA):
        return None
    return f"{run}/transcripts/{name[: -len(_METADATA)]}{_TEXT}"


def _candidates(name: str) -> List[Tuple[str, Tuple[str, ...]]]:
    """``(stem, variants to try)`` readings of a transcript file name, the first that names an item
    winning: the whole name as the stem (``en``, else ``raw``), then, when it ends in what reads as
    a language, the name before it (``raw``)."""
    for suffix, variant in ((".adfree", "adfree"), (".cleaned", "cleaned")):
        if name.endswith(suffix):
            return [(name[: -len(suffix)], (variant,))]
    found: List[Tuple[str, Tuple[str, ...]]] = [(name, ("en", "raw"))]
    lang = _LANG.search(name)
    if lang:
        found.append((name[: lang.start()], ("raw",)))
    return found


def _resolve(
    root: Path, run: str, name: str, *, viewer: Viewer
) -> Optional[Tuple[int, Tuple[str, ...]]]:
    """``(item id, variants to try)`` for ``<run>/transcripts/<name>``: the first reading of
    :func:`_candidates` whose metadata path names a catalog item."""
    for stem, variants in _candidates(name):
        item_id = _item_id(root, f"{run}/metadata/{stem}{_METADATA}", viewer=viewer)
        if item_id is not None:
            return item_id, variants
    return None


def _item_id(root: Path, metadata_relpath: str, *, viewer: Viewer) -> Optional[int]:
    from podcast_scraper.server import catalog_cache

    row: Optional[CatalogEpisodeRow] = next(
        (
            r
            for r in catalog_cache.cached_catalog(root, viewer=viewer)
            if r.metadata_relative_path == metadata_relpath
        ),
        None,
    )
    return row.item_id if row is not None else None


def rows_text_file(
    root: Path, relpath: str, *, viewer: Viewer, shown: bool = False
) -> Optional[Tuple[str, str]]:
    """``(content, media type)`` of the transcript text or segments ``relpath`` names, from rows;
    None when it names nothing the rows hold. The text is the stored body, whose offsets quote
    highlights are measured on; ``shown`` writes its turn labels as the speakers are shown
    (:func:`shown_body`), for a reader that uses no offsets."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.importers.corpus_documents import (
        joined_body,
        served_document,
        TRANSCRIPT,
    )
    from podcast_scraper.db.transcript_segments import raw_segments, shown_body

    match = _TRANSCRIPT_PATH.match(relpath)
    if match is None:
        return None
    run, name = match.groups()
    if name.endswith(_SEGMENTS):
        base, segments = name[: -len(_SEGMENTS)], True
    elif name.endswith(_TEXT):
        base, segments = name[: -len(_TEXT)], False
    else:
        return None
    resolved = _resolve(root, run, base, viewer=viewer)
    if resolved is None:
        return None
    item_id, variants = resolved
    with read_connection(corpus_ro_engine()) as conn:
        for variant in variants:
            if segments:
                entries = raw_segments(conn, item_id, variant)
                if entries is not None:
                    return json.dumps(entries, ensure_ascii=False), "application/json"
                continue
            served = served_document(conn, item_id, TRANSCRIPT, variant)
            if served is not None:
                body = (shown_body if shown else joined_body)(conn, item_id, served[0])
                return body, "text/plain; charset=utf-8"
    return None
