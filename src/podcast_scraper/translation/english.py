"""An episode's English title and description in place of the source's, the source kept beside
(#2776): the app is English, the transcript the only place a listener chooses a language (the
operator, 2026-12-10).

One function, :func:`with_english`, for every way an episode is served: the rows import and the
nightly writer (``db.corpus_rows.item_row``), the files catalog (``server.corpus_catalog``) and
the files search index (``search.indexer``), so a surface is English whichever way it is built.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from podcast_scraper.translation.artifacts import translation_json_path

#: What an English description must carry unchanged from its source: links, addresses, handles.
_KEPT_VERBATIM = re.compile(r"https?://\S+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+|@\w+")
_FINAL_PUNCTUATION = ".!?…"


def _str(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _english_title(source: str, english: Optional[str]) -> Optional[str]:
    """``english`` as the title, ending as the source does: the model adds a full stop the source
    never had (item 10: "Building Trails That Last.")."""
    english = (english or "").strip()
    if not english:
        return None
    if english[-1] == "." and source.rstrip()[-1:] not in _FINAL_PUNCTUATION:
        english = english[:-1].rstrip()
    return english or None


def _keeps_verbatim(source: str, english: str) -> bool:
    """Whether every link, address and handle of ``source`` is in ``english`` unchanged."""
    return all(token.rstrip(".,;:)") in english for token in _KEPT_VERBATIM.findall(source))


def with_english(
    title: str, type_attrs: Mapping[str, Any], translation: Optional[Mapping[str, Any]]
) -> tuple[str, dict[str, Any]]:
    """An episode's served ``title`` and ``type_attrs`` with its English title and description in
    place of the source's, each source kept beside it (``title_original``,
    ``description_original``). ``translation`` is the episode's ``.translation.json`` (its
    ``item_sidecars`` row): ``title_en`` is kept whatever the body's outcome, as the title is
    translated apart from it; a description is used only when every link, address and handle
    survived. No translation, or an English text that is empty or the source's own, leaves that
    field as it is. A row already made English gives itself back."""
    attrs = dict(type_attrs)
    source_title = _str(attrs.get("title_original")) or title
    english = _english_title(source_title, (translation or {}).get("title_en"))
    if english and english != source_title:
        title, attrs["title_original"] = english, source_title
    source_text = _str(attrs.get("description_original")) or _str(attrs.get("description"))
    english_text = _str((translation or {}).get("description_en"))
    if source_text and english_text and english_text != source_text:
        if _keeps_verbatim(source_text, english_text):
            attrs["description"], attrs["description_original"] = english_text, source_text
    return title, attrs


def episode_translation(
    metadata_path: str | Path, doc: Mapping[str, Any]
) -> Optional[dict[str, Any]]:
    """Files mode: the episode's ``.translation.json`` beside the transcript its metadata names
    (``content.transcript_file_path``, relative to the run directory), or None when it names none
    or the file is absent or not a JSON object. An absolute (container) transcript path is read
    from the run directory by its name, as the files catalog reads transcripts."""
    content = doc.get("content")
    named = _str(content.get("transcript_file_path")) if isinstance(content, Mapping) else None
    if named is None:
        return None
    run = Path(metadata_path).parent.parent
    rel = named
    if os.path.isabs(named):
        rel = os.path.join("transcripts", os.path.basename(named))
    try:
        found = json.loads(Path(translation_json_path(rel, str(run))).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None
